from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

logger = logging.getLogger(__name__)


def _load_processed(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    proc = project_root / "data" / "processed"
    ds_path = proc / "dataset_news_days.csv.gz"
    news_path = proc / "news_overnight_filtered.csv.gz"

    if not ds_path.exists() or not news_path.exists():
        raise FileNotFoundError(
            "Missing processed outputs. Run: "
            "python -m src.features.build_dataset"
        )

    df = pd.read_csv(ds_path)
    df_news = pd.read_csv(news_path)
    df_news["timestamp"] = pd.to_datetime(
        df_news["timestamp"], utc=True
    ).dt.tz_convert("America/New_York")
    df_news["trading_date"] = pd.to_datetime(
        df_news["trading_date"]
    ).dt.normalize()
    return df, df_news


def run_negative_eda(project_root: Path) -> None:
    out_dir = project_root / "data" / "processed"
    df, df_news = _load_processed(project_root)

    # 1) Distribution of news timestamps relative to market open
    # seconds-to-open: negative means before open
    market_open = df_news["trading_date"].dt.tz_localize(
        "America/New_York"
    ) + pd.Timedelta(hours=9, minutes=30)
    sec_to_open = (df_news["timestamp"] - market_open).dt.total_seconds()

    ts_summary = pd.DataFrame(
        {
            "n": [int(sec_to_open.notna().sum())],
            "min_sec_to_open": [float(np.nanmin(sec_to_open))],
            "p01_sec_to_open": [float(np.nanpercentile(sec_to_open, 1))],
            "p05_sec_to_open": [float(np.nanpercentile(sec_to_open, 5))],
            "median_sec_to_open": [float(np.nanpercentile(sec_to_open, 50))],
            "p95_sec_to_open": [float(np.nanpercentile(sec_to_open, 95))],
            "p99_sec_to_open": [float(np.nanpercentile(sec_to_open, 99))],
            "max_sec_to_open": [float(np.nanmax(sec_to_open))],
        }
    )

    # 2) % of total trading days that have overnight news
    all_days = (
        df[["symbol", "trading_date"]]
        .drop_duplicates()
        .rename(columns={"trading_date": "date"})
    )

    # load full price calendar for denominator
    prices_path = (
        project_root / "data" / "raw" / "temp_prices_2021_2024_anon.tsv"
    )
    prices = pd.read_csv(prices_path, sep="\t", usecols=["date", "symbol"])
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()

    denom = prices.drop_duplicates().shape[0]
    numer = all_days.shape[0]
    coverage = pd.DataFrame(
        {
            "news_days": [int(numer)],
            "total_trading_days": [int(denom)],
            "pct_days_with_news": [
                float(numer / denom) if denom > 0 else float("nan")
            ],
        }
    )

    # 3) Distribution of r_CO and r_OC
    ret_summary = pd.DataFrame(
        {
            "metric": ["r_CO", "r_OC"],
            "n": [
                int(df["r_CO"].notna().sum()),
                int(df["r_OC"].notna().sum()),
            ],
            "mean": [float(df["r_CO"].mean()), float(df["r_OC"].mean())],
            "std": [
                float(df["r_CO"].std(ddof=1)),
                float(df["r_OC"].std(ddof=1)),
            ],
            "p01": [
                float(df["r_CO"].quantile(0.01)),
                float(df["r_OC"].quantile(0.01)),
            ],
            "p50": [
                float(df["r_CO"].quantile(0.50)),
                float(df["r_OC"].quantile(0.50)),
            ],
            "p99": [
                float(df["r_CO"].quantile(0.99)),
                float(df["r_OC"].quantile(0.99)),
            ],
        }
    )

    # 4) Correlation between r_CO and r_OC
    corr = pd.DataFrame(
        {"corr_rCO_rOC": [float(df[["r_CO", "r_OC"]].corr().iloc[0, 1])]}
    )

    # 5) Number of headlines per (ticker, date)
    headline_summary = pd.DataFrame(
        {
            "n_news_days": [int(df["num_headlines"].notna().sum())],
            "mean": [float(df["num_headlines"].mean())],
            "p50": [float(df["num_headlines"].quantile(0.50))],
            "p90": [float(df["num_headlines"].quantile(0.90))],
            "p99": [float(df["num_headlines"].quantile(0.99))],
            "max": [float(df["num_headlines"].max())],
        }
    )

    ts_summary.to_csv(
        out_dir / "eda_timestamp_relative_to_open.csv", index=False
    )
    coverage.to_csv(out_dir / "eda_news_day_coverage.csv", index=False)
    ret_summary.to_csv(out_dir / "eda_return_summary.csv", index=False)
    corr.to_csv(out_dir / "eda_return_corr.csv", index=False)
    headline_summary.to_csv(
        out_dir / "eda_headline_count_summary.csv", index=False
    )


def check_temporal_consistency(df: pd.DataFrame) -> None:
    """Verify trading_date is monotonically increasing per symbol.

    Logs a warning for any symbol whose trading dates are not in
    non-decreasing order, which would indicate a data-integrity
    problem in the sorted price/news feed.
    """
    dates = pd.to_datetime(df["trading_date"]).dt.normalize()
    grouped = df.assign(_td=dates).groupby("symbol")["_td"]
    for symbol, group_dates in grouped:
        ordered = group_dates.sort_values()
        if not ordered.is_monotonic_increasing:
            logger.warning(
                "Temporal inconsistency for symbol %s: trading_date "
                "is not monotonically increasing.",
                symbol,
            )


def check_weekend_trading_dates(df: pd.DataFrame) -> None:
    """Flag any trading_date that falls on a weekend.

    Trading data should never contain Saturday/Sunday entries; their
    presence signals a calendar or ingestion bug.
    """
    dates = pd.to_datetime(df["trading_date"]).dt.normalize()
    weekend_mask = dates.dt.dayofweek >= 5
    n_weekends = int(weekend_mask.sum())
    if n_weekends > 0:
        logger.warning(
            "Found %d trading_date(s) falling on a weekend "
            "(should not exist in trading data).",
            n_weekends,
        )


def check_trading_day_gaps(df: pd.DataFrame) -> None:
    """Flag gaps >5 calendar days between consecutive trading dates.

    A gap larger than five calendar days for a single symbol may
    indicate missing trading days (e.g. an incomplete feed around
    holidays or outages).
    """
    dates = pd.to_datetime(df["trading_date"]).dt.normalize()
    grouped = df.assign(_td=dates).groupby("symbol")["_td"]
    for symbol, group_dates in grouped:
        ordered = group_dates.drop_duplicates().sort_values()
        gaps = ordered.diff()
        big_gaps = gaps[gaps > pd.Timedelta(days=5)]
        if not big_gaps.empty:
            logger.warning(
                "Symbol %s has %d gap(s) >5 calendar days "
                "between consecutive trading dates.",
                symbol,
                int(big_gaps.shape[0]),
            )


def check_overnight_window(df_news: pd.DataFrame) -> None:
    """Verify news timestamps fall in the overnight window.

    The overnight window is defined as
    ``prev_close < timestamp < market_open`` where ``prev_close`` is
    the previous business day's 16:00 ET close and ``market_open`` is
    09:30 ET on the trading date. Timestamps outside this window may
    indicate a filtering or timezone bug.
    """
    trading_date = pd.to_datetime(df_news["trading_date"]).dt.normalize()
    market_open = trading_date.tz_localize("America/New_York") + pd.Timedelta(
        hours=9, minutes=30
    )
    prev_close = (trading_date - BDay(1)).tz_localize(
        "America/New_York"
    ) + pd.Timedelta(hours=16, minutes=0)
    timestamp = pd.to_datetime(df_news["timestamp"], utc=True).dt.tz_convert(
        "America/New_York"
    )
    outside = (timestamp <= prev_close) | (timestamp >= market_open)
    n_outside = int(outside.sum())
    if n_outside > 0:
        logger.warning(
            "%d news timestamp(s) fall outside the overnight window "
            "(prev_close < timestamp < market_open).",
            n_outside,
        )


def run_temporal_calendar_checks(project_root: Path) -> None:
    """Run temporal-consistency and calendar edge-case checks.

    Loads the processed outputs and applies the four new checks,
    logging warnings for any edge cases discovered. Existing
    validation logic is untouched.
    """
    df, df_news = _load_processed(project_root)
    check_temporal_consistency(df)
    check_weekend_trading_dates(df)
    check_trading_day_gaps(df)
    check_overnight_window(df_news)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    run_negative_eda(project_root)
    run_temporal_calendar_checks(project_root)


if __name__ == "__main__":
    main()
