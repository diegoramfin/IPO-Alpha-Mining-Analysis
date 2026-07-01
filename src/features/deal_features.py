"""Advanced offering discount features with stationarity handling."""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def calculate_rolling_hurst(series: pd.Series, window: int = 20) -> pd.Series:
    """Calculate Hurst exponent for time series in rolling windows.

    Args:
        series: Time series data
        window: Rolling window size

    Returns:
        Series with Hurst exponent values
    """

    def hurst_exponent(ts):
        """Calculate Hurst exponent for a single time series."""
        try:
            if len(ts) < 10:
                return np.nan

            # Create lags
            lags = range(2, min(20, len(ts) // 2))

            # Calculate variances for different lags
            tau = [
                np.sqrt(np.std(np.subtract(ts[lag:], ts[:-lag])))
                for lag in lags
            ]

            # Fit log-log regression
            poly = np.polyfit(np.log(lags), np.log(tau), 1)
            hurst = poly[0] * 2.0

            return hurst
        except Exception:
            return np.nan

    return (
        series.rolling(window=window, min_periods=10)
        .apply(hurst_exponent, raw=False)
        .shift(1)
    )


def check_stationarity(
    series: pd.Series, alpha: float = 0.05
) -> Tuple[bool, float]:
    """Check if series is stationary using Augmented Dickey-Fuller test.

    Args:
        series: Time series data
        alpha: Significance level

    Returns:
        Tuple of (is_stationary, p_value)
    """
    try:
        result = stats.adfuller(series.dropna())
        p_value = result[1]
        is_stationary = p_value < alpha
        return is_stationary, p_value
    except Exception:
        return False, np.nan


def make_stationary(series: pd.Series, method: str = "auto") -> pd.Series:
    """Transform series to stationary form.

    Args:
        series: Time series data
        method: Transformation method ('auto', 'diff',
            'log_diff', 'pct_change')

    Returns:
        Stationary series
    """
    if method == "auto":
        # Try different transformations
        methods_to_try = ["diff", "log_diff", "pct_change"]

        for method in methods_to_try:
            transformed = make_stationary(series, method)
            is_stat, _ = check_stationarity(transformed)
            if is_stat:
                logger.debug(f"Made series stationary using {method}")
                return transformed

        # If none work, use simple diff
        logger.debug("Using simple diff as fallback")
        return series.diff()

    elif method == "diff":
        return series.diff()

    elif method == "log_diff":
        return np.log(series).diff()

    elif method == "pct_change":
        return series.pct_change()

    else:
        raise ValueError(f"Unknown method: {method}")


def build_offering_discount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build advanced offering discount features with stationarity handling.

    Args:
        df: DataFrame with existing features including tf_offering_price

    Returns:
        DataFrame with new offering discount features
    """
    logger.info("Building offering discount features...")

    df_features = df.copy()

    # 1. Delta of offering_discount rolling quantiles (using close_prev)
    if "tf_offering_price" in df.columns and "close_prev" in df.columns:
        logger.info("  Computing offering discount rolling quantiles...")

        # Calculate offering discount relative to previous close price
        offering_discount_close_prev = (
            (df["tf_offering_price"] - df["close_prev"]) / df["close_prev"]
        ).where(df["close_prev"] > 0, 0)
        offering_discount_close_prev = offering_discount_close_prev.fillna(0)

        # Also calculate discount relative to open price
        if "open" in df.columns:
            offering_discount_open = (
                (df["tf_offering_price"] - df["open"]) / df["open"]
            ).where(df["open"] > 0, 0)
            offering_discount_open = offering_discount_open.fillna(0)

        # Rolling quantiles for close_prev discount
        for window in [5, 10, 20]:
            for q in [0.25, 0.5, 0.75]:
                col_name = f"offdiscount_closeprev_roll{window}_q{int(q*100)}"
                df_features[col_name] = (
                    offering_discount_close_prev.rolling(window=window)
                    .quantile(q)
                    .shift(1)
                )

        # Rolling quantiles for open discount
        if "open" in df.columns:
            for window in [5, 10, 20]:
                for q in [0.25, 0.5, 0.75]:
                    col_name = f"offdiscount_open_roll{window}_q{int(q*100)}"
                    df_features[col_name] = (
                        offering_discount_open.rolling(window=window)
                        .quantile(q)
                        .shift(1)
                    )

        # Delta of rolling quantiles (change over time) for close_prev
        for window in [5, 10, 20]:
            for q in [0.25, 0.5, 0.75]:
                base_col = f"offdiscount_closeprev_roll{window}_q{int(q*100)}"
                delta_col = f"{base_col}_delta"
                df_features[delta_col] = df_features[base_col].diff()

                # Make stationary
                stat_col = f"{delta_col}_stationary"
                df_features[stat_col] = make_stationary(df_features[delta_col])

        # Delta of rolling quantiles for open discount
        if "open" in df.columns:
            for window in [5, 10, 20]:
                for q in [0.25, 0.5, 0.75]:
                    base_col = f"offdiscount_open_roll{window}_q{int(q*100)}"
                    delta_col = f"{base_col}_delta"
                    df_features[delta_col] = df_features[base_col].diff()

                    # Make stationary
                    stat_col = f"{delta_col}_stationary"
                    df_features[stat_col] = make_stationary(
                        df_features[delta_col]
                    )

        logger.info(
            "    Added %d discount quantile features",
            len([c for c in df_features.columns if "offdiscount" in c]),
        )

    # 2. Delta of current offering discount - previous
    #    (both close_prev and open)
    if "tf_offering_price" in df.columns and "close_prev" in df.columns:
        logger.info("  Computing offering discount deltas...")

        # Current discount using close_prev
        current_discount_close_prev = (
            (df["tf_offering_price"] - df["close_prev"]) / df["close_prev"]
        ).where(df["close_prev"] > 0, 0)
        current_discount_close_prev = current_discount_close_prev.fillna(0)

        # Current discount using open
        if "open" in df.columns:
            current_discount_open = (
                (df["tf_offering_price"] - df["open"]) / df["open"]
            ).where(df["open"] > 0, 0)
            current_discount_open = current_discount_open.fillna(0)

        # Previous discount (lagged) for close_prev
        for lag in [1, 2, 5]:
            prev_discount = current_discount_close_prev.shift(lag)
            delta_col = f"offdiscount_closeprev_delta_lag{lag}"
            df_features[delta_col] = (
                current_discount_close_prev - prev_discount
            )

            # Make stationary
            stat_col = f"{delta_col}_stationary"
            df_features[stat_col] = make_stationary(df_features[delta_col])

        # Previous discount (lagged) for open
        if "open" in df.columns:
            for lag in [1, 2, 5]:
                prev_discount = current_discount_open.shift(lag)
                delta_col = f"offdiscount_open_delta_lag{lag}"
                df_features[delta_col] = current_discount_open - prev_discount

                # Make stationary
                stat_col = f"{delta_col}_stationary"
                df_features[stat_col] = make_stationary(df_features[delta_col])

        logger.info(
            "    Added %d discount delta features",
            len([c for c in df_features.columns if "offdiscount_delta" in c]),
        )

    # 3. Rolling Hurst exponent of offering discount
    #    (both close_prev and open)
    if "tf_offering_price" in df.columns and "close_prev" in df.columns:
        logger.info("  Computing offering discount Hurst exponent...")

        # Hurst for close_prev discount
        offering_discount_close_prev = (
            (df["tf_offering_price"] - df["close_prev"]) / df["close_prev"]
        ).where(df["close_prev"] > 0, 0)
        offering_discount_close_prev = offering_discount_close_prev.fillna(0)

        # Rolling Hurst exponent for different windows (close_prev)
        for window in [10, 20, 30]:
            hurst_col = f"offdiscount_closeprev_hurst_{window}"
            df_features[hurst_col] = calculate_rolling_hurst(
                offering_discount_close_prev, window
            )

        # Hurst for open discount
        if "open" in df.columns:
            offering_discount_open = (
                (df["tf_offering_price"] - df["open"]) / df["open"]
            ).where(df["open"] > 0, 0)
            offering_discount_open = offering_discount_open.fillna(0)

            # Rolling Hurst exponent for different windows (open)
            for window in [10, 20, 30]:
                hurst_col = f"offdiscount_open_hurst_{window}"
                df_features[hurst_col] = calculate_rolling_hurst(
                    offering_discount_open, window
                )

        logger.info(
            "    Added %d Hurst features",
            len([c for c in df_features.columns if "offdiscount_hurst" in c]),
        )

    # 4. Offering discount and volume interaction features
    #    (both close_prev and open)
    if "tf_offering_price" in df.columns and "close_prev" in df.columns:
        logger.info("  Computing offering discount-volume interactions...")

        # Discount using close_prev
        offering_discount_close_prev = (
            (df["tf_offering_price"] - df["close_prev"]) / df["close_prev"]
        ).where(df["close_prev"] > 0, 0)
        offering_discount_close_prev = offering_discount_close_prev.fillna(0)

        # Discount using open
        if "open" in df.columns:
            offering_discount_open = (
                (df["tf_offering_price"] - df["open"]) / df["open"]
            ).where(df["open"] > 0, 0)
            offering_discount_open = offering_discount_open.fillna(0)

        # Get volume features
        volume_cols = [c for c in df.columns if "volume" in c.lower()]

        for vol_col in volume_cols:
            if vol_col in df.columns:
                # Close_prev interactions
                interaction_col = (
                    f"offdiscount_closeprev_{vol_col}_interaction"
                )
                df_features[interaction_col] = (
                    offering_discount_close_prev * df[vol_col]
                )

                ratio_col = f"offdiscount_closeprev_{vol_col}_ratio"
                df_features[ratio_col] = offering_discount_close_prev / (
                    df[vol_col].abs() + 1e-8
                )

                for window in [10, 20]:
                    corr_col = f"offdiscount_closeprev_{vol_col}_corr_{window}"
                    rolling_corr = (
                        offering_discount_close_prev.rolling(window=window)
                        .corr(df[vol_col])
                        .shift(1)
                    )
                    df_features[corr_col] = rolling_corr

                # Open interactions
                if "open" in df.columns:
                    interaction_col = f"offdiscount_open_{vol_col}_interaction"
                    df_features[interaction_col] = (
                        offering_discount_open * df[vol_col]
                    )

                    ratio_col = f"offdiscount_open_{vol_col}_ratio"
                    df_features[ratio_col] = offering_discount_open / (
                        df[vol_col].abs() + 1e-8
                    )

                    for window in [10, 20]:
                        corr_col = f"offdiscount_open_{vol_col}_corr_{window}"
                        rolling_corr = (
                            offering_discount_open.rolling(window=window)
                            .corr(df[vol_col])
                            .shift(1)
                        )
                        df_features[corr_col] = rolling_corr

        logger.info(
            "    Added %d volume interaction features",
            len(
                [
                    c
                    for c in df_features.columns
                    if "offdiscount_" in c and "volume" in c
                ]
            ),
        )

    # 5. Offering price at open vs news price comparison
    if all(
        col in df.columns
        for col in ["tf_offering_price", "open", "close_prev"]
    ):
        logger.info(
            "  Computing offering price vs market price comparisons..."
        )

        # Offering price vs open price
        vs_open = (df["tf_offering_price"] - df["open"]) / df["open"]
        vs_open = vs_open.fillna(0)
        df_features["offprice_vs_open"] = vs_open

        # Offering price vs previous close price (the true discount/premium)
        vs_close_prev = (
            (df["tf_offering_price"] - df["close_prev"]) / df["close_prev"]
        ).where(df["close_prev"] > 0, 0)
        vs_close_prev = vs_close_prev.fillna(0)
        df_features["offprice_vs_close_prev"] = vs_close_prev

        # Offering price premium/discount categories
        df_features["offprice_premium_sign"] = np.sign(vs_open)
        df_features["offprice_premium_large"] = (vs_open.abs() > 0.05).astype(
            int
        )  # >5% premium/discount
        df_features["offprice_premium_medium"] = (
            (vs_open.abs() > 0.02) & (vs_open.abs() <= 0.05)
        ).astype(
            int
        )  # 2-5%
        df_features["offprice_premium_small"] = (
            (vs_open.abs() > 0.005) & (vs_open.abs() <= 0.02)
        ).astype(
            int
        )  # 0.5-2%

        # Rolling statistics of offering price differences
        for window in [5, 10, 20]:
            # Rolling mean of vs_open
            mean_col = f"offprice_vs_open_roll{window}_mean"
            df_features[mean_col] = (
                vs_open.rolling(window=window).mean().shift(1)
            )

            # Rolling std of vs_open
            std_col = f"offprice_vs_open_roll{window}_std"
            df_features[std_col] = (
                vs_open.rolling(window=window).std().shift(1)
            )

            # Rolling z-score
            zscore_col = f"offprice_vs_open_roll{window}_zscore"
            df_features[zscore_col] = vs_open / (
                vs_open.rolling(window=window).std().shift(1) + 1e-8
            )

        logger.info(
            "    Added %d offering price comparison features",
            len([c for c in df_features.columns if "offprice" in c]),
        )

    # 6. Stationarity checks and transformations
    logger.info("  Performing stationarity checks...")

    # Check stationarity of key features and add flags
    key_features = [
        c
        for c in df_features.columns
        if any(x in c.lower() for x in ["offdiscount", "offprice"])
    ]

    stationary_features_added = 0
    for col in key_features[:10]:  # Limit to avoid too many features
        if col in df_features.columns:
            series = df_features[col].dropna()
            if len(series) > 20:  # Need enough data for ADF test
                is_stationary, p_value = check_stationarity(series)
                stat_flag_col = f"{col}_is_stationary"
                pvalue_col = f"{col}_adf_pvalue"

                df_features[stat_flag_col] = is_stationary
                df_features[pvalue_col] = p_value
                stationary_features_added += 2

    logger.info(
        "    Added %d stationarity flag features",
        stationary_features_added,
    )

    # 7. Advanced temporal features (both close_prev and open)
    if "tf_offering_price" in df.columns and "close_prev" in df.columns:
        logger.info("  Computing temporal offering discount features...")

        # Temporal features for close_prev discount
        offering_discount_close_prev = (
            (df["tf_offering_price"] - df["close_prev"]) / df["close_prev"]
        ).where(df["close_prev"] > 0, 0)
        offering_discount_close_prev = offering_discount_close_prev.fillna(0)

        # Temporal features for open discount
        if "open" in df.columns:
            offering_discount_open = (
                (df["tf_offering_price"] - df["open"]) / df["open"]
            ).where(df["open"] > 0, 0)
            offering_discount_open = offering_discount_open.fillna(0)

        # Time since last offering interactions
        if "days_since_last_offering" in df.columns:
            # Close_prev interactions
            df_features["offdiscount_closeprev_days_since_interaction"] = (
                offering_discount_close_prev * df["days_since_last_offering"]
            )
            df_features["offdiscount_closeprev_decay_factor"] = (
                offering_discount_close_prev
                / (df["days_since_last_offering"] + 1)
            )

            # Open interactions
            if "open" in df.columns:
                df_features["offdiscount_open_days_since_interaction"] = (
                    offering_discount_open * df["days_since_last_offering"]
                )
                df_features["offdiscount_open_decay_factor"] = (
                    offering_discount_open
                    / (df["days_since_last_offering"] + 1)
                )

        # Momentum of discount changes for close_prev
        for window in [3, 5, 10]:
            momentum_col = f"offdiscount_closeprev_momentum_{window}"
            df_features[momentum_col] = (
                offering_discount_close_prev.pct_change(window)
            )

        # Momentum of discount changes for open
        if "open" in df.columns:
            for window in [3, 5, 10]:
                momentum_col = f"offdiscount_open_momentum_{window}"
                df_features[momentum_col] = offering_discount_open.pct_change(
                    window
                )

        # Volatility of discount for close_prev
        for window in [5, 10, 20]:
            vol_col = f"offdiscount_closeprev_volatility_{window}"
            df_features[vol_col] = (
                offering_discount_close_prev.rolling(window=window)
                .std()
                .shift(1)
            )

        # Volatility of discount for open
        if "open" in df.columns:
            for window in [5, 10, 20]:
                vol_col = f"offdiscount_open_volatility_{window}"
                df_features[vol_col] = (
                    offering_discount_open.rolling(window=window)
                    .std()
                    .shift(1)
                )

        logger.info(
            "    Added %d temporal features",
            len(
                [
                    c
                    for c in df_features.columns
                    if any(
                        x in c.lower()
                        for x in ["momentum", "volatility", "decay"]
                    )
                    and "offdiscount" in c
                ]
            ),
        )

    # Count total new features
    original_cols = set(df.columns)
    new_cols = set(df_features.columns) - original_cols

    logger.info(f"Built {len(new_cols)} offering discount features")

    return df_features


def main():
    """Test the offering discount features."""
    from pathlib import Path

    import pandas as pd

    # Load dataset
    project_root = Path(".")
    ds_path = project_root / "data" / "processed" / "dataset_news_days.csv.gz"

    if not ds_path.exists():
        print(f"❌ Missing dataset at {ds_path}")
        return

    df = pd.read_csv(ds_path)
    print(f"✅ Loaded dataset: {df.shape}")

    # Build features
    df_features = build_offering_discount_features(df)

    # Show new features
    new_features = [c for c in df_features.columns if c not in df.columns]
    print("Added {} new offering discount features:".format(len(new_features)))

    # Group by feature type
    feature_groups = {
        "quantile": [c for c in new_features if "roll" in c and "q" in c],
        "delta": [c for c in new_features if "delta" in c],
        "hurst": [c for c in new_features if "hurst" in c],
        "volume_interaction": [c for c in new_features if "volume" in c],
        "price_comparison": [c for c in new_features if "offprice" in c],
        "stationarity": [
            c for c in new_features if "stationary" in c or "adf" in c
        ],
        "temporal": [
            c
            for c in new_features
            if any(x in c for x in ["momentum", "volatility", "decay"])
        ],
    }

    for group_name, features in feature_groups.items():
        if features:
            print(f"  {group_name}: {len(features)} features")
            for f in features[:3]:  # Show first 3
                print(f"    - {f}")
            if len(features) > 3:
                print(f"    ... and {len(features) - 3} more")

    print("\nOffering discount features built successfully!")


if __name__ == "__main__":
    main()
