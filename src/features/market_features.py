from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Suppress expected divide by zero warnings in log calculations
warnings.filterwarnings(
    "ignore", "divide by zero encountered in log", RuntimeWarning
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TechnicalConfig:
    """Configuration for technical analysis features."""

    # Rolling window sizes
    vol_windows: tuple[int, ...] = (5, 10, 20)
    momentum_windows: tuple[int, ...] = (5, 10, 20)

    # High/low lookback periods
    highlow_windows: tuple[int, ...] = (20, 60, 252)

    # Volume analysis windows
    volume_windows: tuple[int, ...] = (5, 20)


def build_technical_features(
    df_prices: pd.DataFrame, config: TechnicalConfig | None = None
) -> pd.DataFrame:
    """Build technical analysis features from OHLCV data.

    Features include:
    - Rolling volatility (multiple windows)
    - Momentum indicators (returns over various periods)
    - New highs/lows detection
    - Volume analysis
    - Price gaps

    Args:
        df_prices: DataFrame with columns [symbol, date, open, high,
            low, close, volume]
        config: Configuration for feature parameters

    Returns:
        DataFrame with technical features indexed by (symbol, date)
    """
    if config is None:
        config = TechnicalConfig()

    logger.info("Building technical analysis features...")

    df = df_prices.sort_values(["symbol", "date"]).copy()

    # Ensure required columns exist
    required_cols = ["symbol", "date", "open", "high", "low", "close"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    features = []

    # 1. Volatility features
    vol_features = _build_volatility_features(df, config)
    features.append(vol_features)
    logger.info(f"  Built {len(vol_features.columns)} volatility features")

    # 2. Momentum features
    momentum_features = _build_momentum_features(df, config)
    features.append(momentum_features)
    logger.info(f"  Built {len(momentum_features.columns)} momentum features")

    # 3. High/Low features
    highlow_features = _build_highlow_features(df, config)
    features.append(highlow_features)
    logger.info(f"  Built {len(highlow_features.columns)} high/low features")

    # 4. Volume features (if available)
    if "volume" in df.columns:
        volume_features = _build_volume_features(df, config)
        features.append(volume_features)
        logger.info(f"  Built {len(volume_features.columns)} volume features")

    # 5. Gap features
    gap_features = _build_gap_features(df)
    features.append(gap_features)
    logger.info(f"  Built {len(gap_features.columns)} gap features")

    # Combine all features
    result = pd.concat(features, axis=1)
    result = result.reset_index()

    logger.info(
        f"Total technical features: {len(result.columns) - 2}"
    )  # Exclude symbol, date

    return result


def _build_volatility_features(
    df: pd.DataFrame, config: TechnicalConfig
) -> pd.DataFrame:
    """Build rolling volatility features."""

    # Calculate log returns
    df = df.copy()
    df["close_prev"] = df.groupby("symbol", sort=False)["close"].shift(1)
    df["log_ret"] = np.log(df["close"] / df["close_prev"]).where(
        (df["close"] > 0) & (df["close_prev"] > 0)
    )

    features = {}

    for window in config.vol_windows:
        # Realized volatility
        vol_col = f"tech_vol{window}"
        vol_series = (
            df.groupby("symbol", sort=False)["log_ret"]
            .rolling(window, min_periods=max(5, window // 2))
            .std()
            .reset_index(level=0, drop=True)
        )

        # Shift so we only know vol through t-1
        features[vol_col] = (
            df.groupby("symbol", sort=False)
            .apply(lambda g: vol_series.loc[g.index].shift(1))
            .reset_index(level=0, drop=True)
        )

    # Volatility of volatility (vol regime changes)
    if 20 in config.vol_windows:
        vol20 = features["tech_vol20"]
        features["tech_vol_of_vol"] = (
            df.groupby("symbol", sort=False)
            .apply(
                lambda g: vol20.loc[g.index].rolling(20, min_periods=10).std()
            )
            .reset_index(level=0, drop=True)
        )

    result = pd.DataFrame(features, index=df.index)
    result["symbol"] = df["symbol"]
    result["date"] = df["date"]

    return result.set_index(["symbol", "date"])


def _build_momentum_features(
    df: pd.DataFrame, config: TechnicalConfig
) -> pd.DataFrame:
    """Build momentum and return-based features."""

    df = df.copy()
    features = {}

    for window in config.momentum_windows:
        # Simple return over window
        ret_col = f"tech_ret{window}d"
        ret_series = df.groupby("symbol", sort=False)["close"].pct_change(
            periods=window
        )

        # Shift to avoid lookahead
        features[ret_col] = (
            df.groupby("symbol", sort=False)
            .apply(lambda g: ret_series.loc[g.index].shift(1))
            .reset_index(level=0, drop=True)
        )

    # Trend strength: ratio of recent to longer-term returns
    if 5 in config.momentum_windows and 20 in config.momentum_windows:
        features["tech_trend_strength"] = features["tech_ret5d"] / (
            features["tech_ret20d"].abs() + 1e-8
        )

    result = pd.DataFrame(features, index=df.index)
    result["symbol"] = df["symbol"]
    result["date"] = df["date"]

    return result.set_index(["symbol", "date"])


def _build_highlow_features(
    df: pd.DataFrame, config: TechnicalConfig
) -> pd.DataFrame:
    """Build features based on new highs/lows."""

    df = df.copy()
    df["close_prev"] = df.groupby("symbol", sort=False)["close"].shift(1)
    features = {}

    for window in config.highlow_windows:
        # Rolling max/min
        rolling_high = (
            df.groupby("symbol", sort=False)["high"]
            .rolling(window, min_periods=max(10, window // 2))
            .max()
            .reset_index(level=0, drop=True)
        )

        rolling_low = (
            df.groupby("symbol", sort=False)["low"]
            .rolling(window, min_periods=max(10, window // 2))
            .min()
            .reset_index(level=0, drop=True)
        )

        # Shift to avoid lookahead (already done, just need to apply per group)
        rolling_high_shifted = (
            df.groupby("symbol", sort=False)
            .apply(lambda g: rolling_high.loc[g.index].shift(1))
            .reset_index(level=0, drop=True)
        )

        rolling_low_shifted = (
            df.groupby("symbol", sort=False)
            .apply(lambda g: rolling_low.loc[g.index].shift(1))
            .reset_index(level=0, drop=True)
        )

        # Distance from high/low (normalized)
        # Handle division by zero and clip extreme values
        features[f"tech_pct_from_high{window}d"] = (
            ((df["close_prev"] - rolling_high_shifted) / rolling_high_shifted)
            .replace([np.inf, -np.inf], np.nan)
            .clip(lower=-1.0, upper=1.0)
        )

        features[f"tech_pct_from_low{window}d"] = (
            ((df["close_prev"] - rolling_low_shifted) / rolling_low_shifted)
            .replace([np.inf, -np.inf], np.nan)
            .clip(
                lower=-1.0, upper=10.0
            )  # Can be large for stocks recovering from lows
        )

        # Binary: at new high/low (handle NaN in rolling values)
        features[f"tech_at_high{window}d"] = (
            (df["close_prev"] >= rolling_high_shifted * 0.995)
            & rolling_high_shifted.notna()
        ).astype(int)

        features[f"tech_at_low{window}d"] = (
            (df["close_prev"] <= rolling_low_shifted * 1.005)
            & rolling_low_shifted.notna()
        ).astype(int)

    result = pd.DataFrame(features, index=df.index)
    result["symbol"] = df["symbol"]
    result["date"] = df["date"]

    return result.set_index(["symbol", "date"])


def _build_volume_features(
    df: pd.DataFrame, config: TechnicalConfig
) -> pd.DataFrame:
    """Build volume-based features."""

    df = df.copy()
    features = {}

    # Ensure volume is positive
    df["volume"] = df["volume"].clip(lower=0)
    df["volume_prev"] = df.groupby("symbol", sort=False)["volume"].shift(1)

    for window in config.volume_windows:
        # Average volume
        avg_vol = (
            df.groupby("symbol", sort=False)["volume"]
            .rolling(window, min_periods=max(3, window // 2))
            .mean()
            .reset_index(level=0, drop=True)
        )

        # Shift to avoid lookahead
        avg_vol = (
            df.groupby("symbol", sort=False)
            .apply(lambda g: avg_vol.loc[g.index].shift(1))
            .reset_index(level=0, drop=True)
        )

        # Relative volume (current vs average)
        # Clip to reasonable range to avoid extreme outliers
        features[f"tech_rel_volume{window}d"] = (
            (df["volume_prev"] / (avg_vol + 1))  # Add 1 to avoid div by zero
            .replace([np.inf, -np.inf], np.nan)
            .clip(lower=0, upper=20)  # Cap at 20x average volume
        )

    # Volume trend (increasing or decreasing)
    if 20 in config.volume_windows:
        features["tech_volume_trend"] = (
            df.groupby("symbol", sort=False)["volume"]
            .pct_change(periods=5)
            .shift(1)
        )

    result = pd.DataFrame(features, index=df.index)
    result["symbol"] = df["symbol"]
    result["date"] = df["date"]

    return result.set_index(["symbol", "date"])


def _build_gap_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features based on overnight gaps."""

    df = df.copy()
    features = {}

    # Previous close
    df["prev_close"] = df.groupby("symbol", sort=False)["close"].shift(1)
    df["close_prev"] = df["prev_close"]
    df["high_prev"] = df.groupby("symbol", sort=False)["high"].shift(1)
    df["low_prev"] = df.groupby("symbol", sort=False)["low"].shift(1)

    # Gap (open vs previous close)
    features["tech_gap"] = (
        ((df["open"] - df["prev_close"]) / df["prev_close"])
        .where(df["prev_close"] > 0)
        .replace([np.inf, -np.inf], np.nan)
        .clip(lower=-0.5, upper=0.5)  # Cap gaps at +/-50%
    )

    # Gap direction
    features["tech_gap_up"] = (
        (features["tech_gap"] > 0.01).fillna(False).astype(int)
    )
    features["tech_gap_down"] = (
        (features["tech_gap"] < -0.01).fillna(False).astype(int)
    )

    # Intraday range
    features["tech_intraday_range"] = (
        ((df["high_prev"] - df["low_prev"]) / df["open"])
        .where(df["open"] > 0)
        .replace([np.inf, -np.inf], np.nan)
        .clip(lower=0, upper=1.0)  # Cap at 100% range
    )

    # Close position in daily range
    range_size_prev = df["high_prev"] - df["low_prev"]
    features["tech_close_position"] = (
        ((df["close_prev"] - df["low_prev"]) / range_size_prev)
        .where(range_size_prev > 0)
        .replace([np.inf, -np.inf], np.nan)
        .clip(lower=0, upper=1.0)
    )

    result = pd.DataFrame(features, index=df.index)
    result["symbol"] = df["symbol"]
    result["date"] = df["date"]

    return result.set_index(["symbol", "date"])
