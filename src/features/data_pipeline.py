from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.basic_text_features import (
    build_structured_text_features,
    extract_offering_price,
)
from src.features.text_features import build_all_advanced_features
from src.features.market_features import build_technical_features
from src.features.deal_features import (
    build_offering_discount_features,
)
from src.utils.io import discover_raw_paths, read_offerings, read_prices
from src.utils.market_time import ensure_ny_tz, session_bounds_for_trading_day

logger = logging.getLogger(__name__)


def _create_direction_bins(r_OC: float) -> int:
    """Create 3-class direction bins from returns.

    Args:
        r_OC: Log return from open to close

    Returns:
        0 for Strong Down (<-2%), 1 for Neutral (-2% to +2%), 2 for Strong Up (>+2%)
    """
    if r_OC < -0.02:
        return 0  # "Strong Down"
    elif r_OC > 0.02:
        return 2  # "Strong Up"
    else:
        return 1  # "Neutral/Small"


def _build_symbol_calendar(df_prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cal: dict[str, pd.DataFrame] = {}
    for sym, g in df_prices.groupby("symbol", sort=False):
        g2 = g[["date"]].drop_duplicates().sort_values("date").reset_index(drop=True)
        g2["prev_trading_date"] = g2["date"].shift(1)
        cal[sym] = g2
    return cal


def _align_news_to_trading_day(
    df_news: pd.DataFrame, calendars: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    df = df_news.copy()
    df["timestamp"] = ensure_ny_tz(df["timestamp"])
    df["ts_date"] = df["timestamp"].dt.normalize()

    aligned_parts: list[pd.DataFrame] = []
    symbols_without_calendar = []
    dropped_news_count = 0

    for sym, g in df.groupby("symbol", sort=False):
        cal = calendars.get(sym)
        if cal is None:
            logger.warning(
                f"No price calendar for symbol {sym}, dropping {len(g)} news items"
            )
            symbols_without_calendar.append(sym)
            dropped_news_count += len(g)
            continue

        dates = cal["date"].to_numpy()
        ts_dates_raw = g["ts_date"]
        if ts_dates_raw.dt.tz is not None:
            ts_dates = ts_dates_raw.dt.tz_localize(None).to_numpy()
            logger.debug(f"Removed timezone from ts_date for symbol {sym}")
        else:
            ts_dates = ts_dates_raw.to_numpy()

        idx = np.searchsorted(dates, ts_dates, side="left")
        g = g.copy()
        g["trading_date"] = pd.NaT
        ok = idx < len(dates)
        g.loc[ok, "trading_date"] = pd.to_datetime(dates[idx[ok]])

        g = g.merge(cal, left_on="trading_date", right_on="date", how="left")
        g = g.drop(columns=["date", "ts_date"], errors="ignore")
        aligned_parts.append(g)

    if not aligned_parts:
        logger.warning(
            f"No news items could be aligned to trading days. Total dropped: {dropped_news_count}"
        )
        return pd.DataFrame(
            columns=list(df.columns) + ["trading_date", "prev_trading_date"]
        )

    out = pd.concat(aligned_parts, ignore_index=True)
    initial_count = len(out)
    out = out.dropna(subset=["trading_date", "prev_trading_date"]).copy()
    final_count = len(out)

    if initial_count > final_count:
        logger.info(
            f"Dropped {initial_count - final_count} news items due to missing trading dates"
        )

    if dropped_news_count > 0:
        logger.info(f"Total news items dropped (no calendar): {dropped_news_count}")
    logger.info(f"Successfully aligned {final_count} news items to trading days")

    return out


def _filter_overnight_window(df_aligned: pd.DataFrame) -> pd.DataFrame:
    """Filter news to strict overnight window: prev_close < timestamp < market_open.

    This ensures no information leakage - only news that arrived after previous close
    and before current market open is used for prediction.
    """
    df = df_aligned.copy()
    initial_count = len(df)
    unique_days = df[["symbol", "trading_date", "prev_trading_date"]].drop_duplicates()
    unique_days = unique_days.copy()
    unique_days["market_open"] = unique_days.apply(
        lambda r: session_bounds_for_trading_day(
            r["trading_date"], r["prev_trading_date"]
        ).market_open,
        axis=1,
    )
    unique_days["prev_close"] = unique_days.apply(
        lambda r: session_bounds_for_trading_day(
            r["trading_date"], r["prev_trading_date"]
        ).prev_close,
        axis=1,
    )

    df = df.merge(
        unique_days[["symbol", "trading_date", "market_open", "prev_close"]],
        on=["symbol", "trading_date"],
        how="left",
    )

    mask = (df["timestamp"] > df["prev_close"]) & (df["timestamp"] < df["market_open"])
    df = df.loc[mask].copy()
    final_count = len(df)

    filtered_out = initial_count - final_count
    if filtered_out > 0:
        logger.warning(
            f"Filtered out {filtered_out} news items outside overnight window"
        )
    logger.info(f"Retained {final_count} news items in valid overnight window")

    # Data quality checks: ensure no information leakage
    if len(df) > 0:
        assert (
            df["timestamp"] < df["market_open"]
        ).all(), "LEAKAGE DETECTED: News after market open!"
        assert (
            df["timestamp"] > df["prev_close"]
        ).all(), "INVALID WINDOW: News before previous close!"
        logger.info("✓ Data quality checks passed: No leakage detected")

    return df.drop(columns=["market_open", "prev_close"], errors="ignore")


def _build_price_features(df_prices: pd.DataFrame) -> pd.DataFrame:
    df = df_prices.sort_values(["symbol", "date"]).copy()

    df["close_prev"] = df.groupby("symbol", sort=False)["close"].shift(1)
    # Avoid invalid logs (non-positive prices). Note: np.where evaluates both branches,
    # so we must mask before applying np.log.
    ratio = (df["close"] / df["close_prev"]).where(
        (df["close"] > 0) & (df["close_prev"] > 0)
    )
    df["log_ret_cc"] = np.log(ratio)

    df["vol20_cc"] = (
        df.groupby("symbol", sort=False)["log_ret_cc"]
        .rolling(20, min_periods=15)
        .std()
        .reset_index(level=0, drop=True)
    )
    # shift so at day t open you only know vol through t-1
    df["vol20_cc"] = df.groupby("symbol", sort=False)["vol20_cc"].shift(1)

    return df[["symbol", "date", "open", "close", "close_prev", "vol20_cc"]]


def _aggregate_news(df_news_overnight: pd.DataFrame) -> pd.DataFrame:
    """Aggregate news features per (symbol, trading_date).

    Combines basic structured text features with advanced features
    (sentiment, complexity, named entities).
    """
    logger.info("Building text features...")

    # Basic structured text features (binary indicators)
    tf = build_structured_text_features(df_news_overnight)
    logger.info(f"  Built {len(tf.columns)} basic text features")

    # Extract offering prices from news text
    offering_prices = extract_offering_price(df_news_overnight)
    tf["tf_offering_price"] = offering_prices
    logger.info(f"  Added offering price extraction feature")

    # Advanced text features (semantic embeddings, clustering, complexity, entities, TF-IDF)
    # All features enabled - PCA will handle dimensionality reduction
    # Similarity features RE-ENABLED for multi-model comparison testing
    # (They hurt ElasticNet but may help tree-based or other models)
    advanced_tf = build_all_advanced_features(
        df_news_overnight,
        include_tfidf=True,  # Now enabled - PCA will reduce dimensions
        include_embeddings=True,
        include_clustering=True,
        include_prototypes=True,  # RE-ENABLED for testing with other models
        include_temporal_novelty=True,  # RE-ENABLED for testing with other models
    )
    logger.info(f"  Built {len(advanced_tf.columns)} advanced text features")

    # Combine all features
    all_features = pd.concat([tf, advanced_tf], axis=1)
    tmp = pd.concat(
        [
            df_news_overnight[["symbol", "trading_date", "timestamp"]],
            all_features,
        ],
        axis=1,
    )

    # Aggregate by (symbol, trading_date)
    agg_cols = [c for c in all_features.columns]
    grouped = tmp.groupby(["symbol", "trading_date"], sort=False)

    # Identify feature types for proper aggregation
    embedding_cols = [c for c in agg_cols if c.startswith("emb_")]
    cluster_sentiment_cols = [
        c
        for c in agg_cols
        if c.startswith("cluster_sentiment_") or c.startswith("cluster_is_")
    ]
    cluster_onehot_cols = [
        c
        for c in agg_cols
        if c.startswith("cluster_")
        and c not in cluster_sentiment_cols
        and c != "cluster_id"
    ]

    # Prototypical scenario similarity features (continuous - use mean)
    proto_sim_cols = [c for c in agg_cols if c.startswith("proto_sim_")]
    proto_stat_cols = [
        c for c in agg_cols if c.startswith("proto_") and c not in proto_sim_cols
    ]

    # Temporal novelty features (continuous - use mean for most, max for some)
    temporal_continuous_cols = [
        c
        for c in agg_cols
        if c.startswith("temporal_")
        and not c.endswith(("_is_novel", "_high", "_medium", "_low"))
    ]
    temporal_binary_cols = [
        c
        for c in agg_cols
        if c.startswith("temporal_")
        and c.endswith(("_is_novel", "_high", "_medium", "_low"))
    ]

    # Remaining columns (counts, binary features)
    continuous_cols = (
        embedding_cols
        + cluster_sentiment_cols
        + proto_sim_cols
        + proto_stat_cols
        + temporal_continuous_cols
    )
    count_cols = [
        c
        for c in agg_cols
        if c not in continuous_cols
        and c not in cluster_onehot_cols
        and c not in temporal_binary_cols
        and c != "cluster_id"
        and c != "proto_best_match_id"
    ]

    # Aggregate with appropriate methods
    out_parts = []

    # Mean for continuous features (embeddings, cluster sentiment)
    if continuous_cols:
        continuous_agg = grouped[continuous_cols].mean().reset_index()
        out_parts.append(continuous_agg)

    # Sum for count-based features
    if count_cols:
        count_agg = grouped[count_cols].sum().reset_index()
        out_parts.append(count_agg)

    # Max for one-hot cluster features (any headline in cluster)
    if cluster_onehot_cols:
        cluster_agg = grouped[cluster_onehot_cols].max().reset_index()
        out_parts.append(cluster_agg)

    # Max for temporal binary features (any headline with high novelty, etc.)
    if temporal_binary_cols:
        temporal_binary_agg = grouped[temporal_binary_cols].max().reset_index()
        out_parts.append(temporal_binary_agg)

    # Mode for cluster_id (most common cluster)
    if "cluster_id" in agg_cols:
        cluster_id_agg = (
            grouped["cluster_id"]
            .agg(lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0])
            .reset_index()
        )
        out_parts.append(cluster_id_agg)

    # Mode for proto_best_match_id (most common prototype match)
    if "proto_best_match_id" in agg_cols:
        proto_match_agg = (
            grouped["proto_best_match_id"]
            .agg(lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0])
            .reset_index()
        )
        out_parts.append(proto_match_agg)

    # Merge all aggregated parts
    if len(out_parts) >= 2:
        out = out_parts[0]
        for part in out_parts[1:]:
            out = out.merge(part, on=["symbol", "trading_date"], how="outer")
    elif len(out_parts) == 1:
        out = out_parts[0]
    else:
        out = grouped[[]].first().reset_index()

    out["num_headlines"] = grouped.size().to_numpy()
    out["first_timestamp"] = grouped["timestamp"].min().to_numpy()
    out["last_timestamp"] = grouped["timestamp"].max().to_numpy()

    # Binary versions (any headline with feature) - only for basic text features
    basic_tf_cols = [c for c in tf.columns]
    for c in basic_tf_cols:
        out[c.replace("tf_", "tf_any_")] = (out[c] > 0).astype(int)

    logger.info(f"Aggregated features for {len(out)} news-days")
    return out


def build_dataset(
    project_root: Path, output_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build leakage-safe dataset for event-driven prediction.

    Returns:
        Tuple of (final_dataset, overnight_news_filtered)
    """
    logger.info("Starting dataset construction pipeline")
    paths = discover_raw_paths(project_root)

    df_prices = read_prices(paths.prices_tsv)
    logger.info(f"Loaded {len(df_prices)} price records")

    df_news = read_offerings(paths.offerings_tsvs)
    logger.info(f"Loaded {len(df_news)} news items")

    calendars = _build_symbol_calendar(df_prices)
    df_aligned = _align_news_to_trading_day(df_news, calendars)
    df_overnight = _filter_overnight_window(df_aligned)

    df_news_agg = _aggregate_news(df_overnight)

    # Build price-based features
    df_pf = _build_price_features(df_prices)

    # Build technical analysis features
    logger.info("Building technical analysis features...")
    df_tech = build_technical_features(df_prices)
    logger.info(f"Built {len(df_tech.columns) - 2} technical features")

    # Merge all features
    df = df_news_agg.merge(
        df_pf,
        left_on=["symbol", "trading_date"],
        right_on=["symbol", "date"],
        how="inner",
    )

    df = df.merge(
        df_tech,
        left_on=["symbol", "trading_date"],
        right_on=["symbol", "date"],
        how="left",
    )

    df = df.drop(columns=["date"], errors="ignore")

    # Log returns require strictly positive prices.
    df = df[(df["open"] > 0) & (df["close"] > 0) & (df["close_prev"] > 0)].copy()

    df["r_CO"] = np.log(
        df["open"] / df["close_prev"]
    )  # Gap return (observable at open)
    df["r_OC"] = np.log(df["close"] / df["open"])  # Intraday return (target - old)
    df["r_CC"] = np.log(df["close"] / df["close_prev"])  # Total return (target - new)
    df["abs_r_CO"] = df["r_CO"].abs()

    # 3-Class Direction Classification Target
    logger.info("Building 3-class direction target...")
    df["target_class"] = df["r_OC"].apply(_create_direction_bins)
    logger.info(f"Class distribution: {df['target_class'].value_counts().to_dict()}")

    # Relative/Normalized Features - normalize by symbol's historical volatility
    logger.info("Building relative and normalized features...")
    df["r_CO_normalized"] = df["r_CO"] / (
        df["vol20_cc"] + 1e-8
    )  # Avoid division by zero
    df["abs_r_CO_normalized"] = df["abs_r_CO"] / (df["vol20_cc"] + 1e-8)

    # Relative to recent performance (if technical features exist)
    if "tech_ret5d" in df.columns and "tech_ret20d" in df.columns:
        df["tech_ret5d_vs_ret20d"] = df["tech_ret5d"] - df["tech_ret20d"]
    if "tech_vol5" in df.columns and "tech_vol10" in df.columns:
        df["tech_vol5_vs_vol10"] = df["tech_vol5"] / (df["tech_vol10"] + 1e-8)

    # Sentiment relative to headline count
    if "sentiment_net" in df.columns:
        df["sentiment_per_headline"] = df["sentiment_net"] / (df["num_headlines"] + 1)

    # Interaction Features - capture feature combinations
    logger.info("Building interaction features...")

    # Gap × Sentiment interaction
    if "sentiment_ratio" in df.columns:
        df["gap_sentiment_interaction"] = df["r_CO"] * df["sentiment_ratio"]

    # Volatility × News volume
    df["vol_news_interaction"] = df["vol20_cc"] * df["num_headlines"]

    # Underwriter × Deal type (if features exist)
    if (
        "ne_has_any_major_underwriter" in df.columns
        and "ne_deal_type_pipe" in df.columns
    ):
        df["underwriter_deal_interaction"] = (
            df["ne_has_any_major_underwriter"] * df["ne_deal_type_pipe"]
        )

    # Offering Discount Features - advanced discount analysis with stationarity handling
    logger.info("Building offering discount features...")
    df = build_offering_discount_features(df)

    # Temporal Features
    logger.info("Building temporal features...")

    # Day of week effects
    df["day_of_week"] = pd.to_datetime(df["trading_date"]).dt.dayofweek

    # Time since last offering for this symbol
    df = df.sort_values(["symbol", "trading_date"])
    df["days_since_last_offering"] = df.groupby("symbol")["trading_date"].diff().dt.days
    df["days_since_last_offering"] = df["days_since_last_offering"].fillna(
        365
    )  # First offering = 365 days

    # convenience
    df["year"] = pd.to_datetime(df["trading_date"]).dt.year

    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "dataset_news_days.csv.gz", index=False)
    df_overnight.to_csv(output_dir / "news_overnight_filtered.csv.gz", index=False)

    logger.info(f"Final dataset: {len(df)} news-days with features")
    logger.info(f"Saved to {output_dir / 'dataset_news_days.csv.gz'}")

    return df, df_overnight


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    project_root = Path(__file__).resolve().parents[2]
    rawdata_dir = project_root / "data" / "raw"
    output_dir = project_root / "data" / "processed"
    build_dataset(project_root=rawdata_dir, output_dir=output_dir)


if __name__ == "__main__":
    main()
