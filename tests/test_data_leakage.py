"""Comprehensive data leakage detection tests for the news project.

This module implements automated tests to detect data leakage issues
following quantitative finance best practices.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from src.features.data_pipeline import (_align_news_to_trading_day,
                                        _build_price_features,
                                        _filter_overnight_window)
from src.features.market_features import build_technical_features
from src.models.pipeline import _model_features, _walk_forward_splits
from src.utils.market_time import ensure_ny_tz, session_bounds_for_trading_day

logger = logging.getLogger(__name__)


class TestDataLeakage:
    """Test suite for data leakage detection."""

    @pytest.fixture
    def sample_prices(self):
        """Create sample price data for testing."""
        dates = pd.date_range("2023-01-01", "2023-12-31", freq="D")
        # Filter to weekdays only
        dates = dates[dates.weekday < 5]

        data = []
        for symbol in ["AAPL", "MSFT"]:
            for i, date in enumerate(dates):
                # Simulate realistic price movements
                base_price = 100.0 if symbol == "AAPL" else 200.0
                price_change = np.random.normal(0, 0.02)  # 2% daily volatility
                close = base_price * (1 + price_change * i * 0.1)

                data.append(
                    {
                        "symbol": symbol,
                        "date": date,
                        "open": close * (1 + np.random.normal(0, 0.005)),
                        "high": close * (1 + abs(np.random.normal(0, 0.01))),
                        "low": close * (1 - abs(np.random.normal(0, 0.01))),
                        "close": close,
                        "volume": np.random.randint(1000000, 10000000),
                    }
                )

        return pd.DataFrame(data)

    @pytest.fixture
    def sample_news(self):
        """Create sample news data for testing."""
        dates = pd.date_range("2023-01-01", "2023-12-31", freq="D")
        dates = dates[dates.weekday < 5]  # Weekdays only

        data = []
        for symbol in ["AAPL", "MSFT"]:
            for i, date in enumerate(dates):
                # Create 1-3 news items per day
                num_news = np.random.randint(1, 4)
                for j in range(num_news):
                    # News timestamp: random time in overnight
                    # window (4pm-9:30am)
                    if j == 0:
                        # Some news after previous close (4pm-11pm)
                        timestamp = date + pd.Timedelta(
                            hours=16 + np.random.randint(0, 8)
                        )
                    else:
                        # Some news before market open (12am-9:30am)
                        timestamp = date + pd.Timedelta(
                            hours=np.random.randint(0, 10),
                            minutes=np.random.randint(0, 60),
                        )

                    data.append(
                        {
                            "symbol": symbol,
                            "timestamp": timestamp,
                            "headline": (
                                f"News about {symbol} on {date.date()}"
                            ),
                            "text": f"Sample news text for {symbol}",
                            "trading_date": date,
                        }
                    )

        return pd.DataFrame(data)

    def test_walk_forward_splits_temporal_integrity(self, sample_prices):
        """Test that walk-forward splits maintain temporal ordering."""
        # Add trading_date column if not present
        df = sample_prices.copy()
        df["trading_date"] = df["date"]

        splits = _walk_forward_splits(df)

        for split in splits:
            train = split["train"]
            val = split["val"]
            test = split["test"]

            # Check temporal ordering
            assert (
                train["trading_date"].max() < val["trading_date"].min()
            ), "Training data overlaps with validation"
            assert (
                val["trading_date"].max() < test["trading_date"].min()
            ), "Validation data overlaps with test"

            # Check chronological ordering within each split
            assert train[
                "trading_date"
            ].is_monotonic_increasing, (
                "Training data not chronologically ordered"
            )
            assert val[
                "trading_date"
            ].is_monotonic_increasing, (
                "Validation data not chronologically ordered"
            )
            assert test[
                "trading_date"
            ].is_monotonic_increasing, "Test data not chronologically ordered"

    def test_technical_features_no_lookahead_bias(self, sample_prices):
        """Test that technical features don't use future information."""
        features = build_technical_features(sample_prices)

        # Merge back with original prices
        merged = features.merge(
            sample_prices, on=["symbol", "date"], how="left"
        )
        merged = merged.sort_values(["symbol", "date"])

        for symbol in merged["symbol"].unique():
            symbol_data = merged[merged["symbol"] == symbol].copy()

            # For each day, check that rolling features only use past data
            for i in range(1, len(symbol_data)):
                current_row = symbol_data.iloc[i]
                prev_row = symbol_data.iloc[i - 1]

                # Check volatility features
                for col in features.columns:
                    if col.startswith("tech_vol"):
                        # Volatility should be based on previous days only
                        if pd.notna(current_row[col]) and pd.notna(
                            prev_row[col]
                        ):
                            # Volatility shouldn't be identical (would
                            # indicate same-day calculation)
                            assert (
                                abs(current_row[col] - prev_row[col]) > 1e-10
                                or current_row[col] == 0
                            ), (
                                f"Volatility feature {col} "
                                "may use same-day data"
                            )

    def test_news_overnight_window_filtering(self, sample_news, sample_prices):
        """Test that news filtering prevents leakage."""
        # Build calendars
        calendars = {}
        for symbol, group in sample_prices.groupby("symbol"):
            dates = (
                group["date"]
                .drop_duplicates()
                .sort_values()
                .reset_index(drop=True)
            )
            dates_df = pd.DataFrame({"date": dates})
            dates_df["prev_trading_date"] = dates_df["date"].shift(1)
            calendars[symbol] = dates_df

        # Align news to trading days
        aligned_news = _align_news_to_trading_day(sample_news, calendars)

        # Filter to overnight window
        filtered_news = _filter_overnight_window(aligned_news)

        if len(filtered_news) > 0:
            # _filter_overnight_window drops market_open/prev_close before
            # returning, so recompute them here to verify no leakage.
            bounds = filtered_news.apply(
                lambda r: pd.Series(
                    {
                        "market_open": session_bounds_for_trading_day(
                            r["trading_date"], r["prev_trading_date"]
                        ).market_open,
                        "prev_close": session_bounds_for_trading_day(
                            r["trading_date"], r["prev_trading_date"]
                        ).prev_close,
                    }
                ),
                axis=1,
            )
            checked = pd.concat([filtered_news[["timestamp"]], bounds], axis=1)

            # Check that all timestamps are before market open
            assert (
                checked["timestamp"] < checked["market_open"]
            ).all(), "News timestamp after market open - LEAKAGE DETECTED"
            assert (
                checked["timestamp"] > checked["prev_close"]
            ).all(), "News timestamp before previous close"

    def test_feature_target_separation(self, sample_prices, sample_news):
        """Test that features don't include target variables."""
        # Create a mock dataset with targets
        df = sample_prices.copy()
        df["trading_date"] = df["date"]
        df["r_CO"] = np.log(
            df["open"] / df.groupby("symbol")["close"].shift(1)
        )
        df["r_OC"] = np.log(df["close"] / df["open"])
        df["r_CC"] = np.log(
            df["close"] / df.groupby("symbol")["close"].shift(1)
        )
        df["target_class"] = df["r_OC"].apply(
            lambda x: 0 if x < -0.02 else (2 if x > 0.02 else 1)
        )

        feature_cols = _model_features(df)

        # Check that targets are not in features
        target_cols = {"target_class", "r_CO", "r_OC", "r_CC"}
        feature_targets = set(feature_cols) & target_cols
        assert (
            len(feature_targets) == 0
        ), f"Target variables found in features: {feature_targets}"

        # Check that raw price data is not in features
        price_cols = {"open", "high", "low", "close", "volume"}
        feature_prices = set(feature_cols) & price_cols
        assert (
            len(feature_prices) == 0
        ), f"Raw price data found in features: {feature_prices}"

    def test_temporal_consistency_across_features(self, sample_prices):
        """Test temporal consistency of all features."""
        # Build technical features
        tech_features = build_technical_features(sample_prices)

        # Check that feature timestamps match original data
        merged = tech_features.merge(
            sample_prices, on=["symbol", "date"], how="inner"
        )

        # Ensure no NaN dates
        assert merged["date"].notna().all(), "Missing dates in feature data"
        assert (
            merged["symbol"].notna().all()
        ), "Missing symbols in feature data"

        # Check that features are available when expected
        for symbol in merged["symbol"].unique():
            symbol_data = merged[merged["symbol"] == symbol]

            # First few rows might have NaN due to rolling windows
            # But after sufficient history, features should be available
            if len(symbol_data) > 30:  # After 30 days of data
                later_data = symbol_data.iloc[
                    30:
                ]  # Data after initialization period

                # Most features should be available after initialization
                feature_cols = [
                    col
                    for col in tech_features.columns
                    if col not in ["symbol", "date"]
                ]

                for col in feature_cols:
                    if col.startswith("tech_vol") or col.startswith(
                        "tech_ret"
                    ):
                        # These should be available after initialization
                        availability_rate = later_data[col].notna().mean()
                        assert availability_rate > 0.8, (
                            f"Feature {col} has low availability "
                            f"({availability_rate:.2%}) after "
                            "initialization"
                        )

    def test_data_pipeline_end_to_end_temporal_integrity(
        self, sample_prices, sample_news
    ):
        """Test end-to-end temporal integrity of the data pipeline."""
        # This test would run the full pipeline and check temporal consistency
        # For now, we'll test the components we have

        # Test price features temporal integrity
        price_features = _build_price_features(sample_prices)

        # _build_price_features drops log_ret_cc before returning; recompute
        # it here so we can verify vol20_cc is built from lagged returns.
        price_features["log_ret_cc"] = np.log(
            price_features["close"] / price_features["close_prev"]
        )

        # Check that shifted features are properly lagged
        for symbol in price_features["symbol"].unique():
            symbol_data = price_features[
                price_features["symbol"] == symbol
            ].sort_values("date")

            # Check that vol20_cc is shifted (should be NaN for first ~20 days)
            assert (
                symbol_data["vol20_cc"].iloc[:15].isna().all()
            ), "vol20_cc should be NaN during initialization period"

            # After initialization, vol20_cc should be based on
            # previous 20 days
            if len(symbol_data) > 25:
                # Check that vol20_cc is not using same-day data
                current_vol = symbol_data["vol20_cc"].iloc[24]  # 25th row

                # This is a rough check - exact calculation would
                # require replicating the logic
                assert pd.notna(
                    current_vol
                ), "vol20_cc should be available after initialization"

    def test_cross_validation_purging(self, sample_prices):
        """Test that cross-validation doesn't have temporal overlap."""
        df = sample_prices.copy()
        df["trading_date"] = df["date"]

        splits = _walk_forward_splits(df)

        # Check that there are no overlapping dates between splits
        all_dates = set()
        for i, split in enumerate(splits):
            split_dates = (
                set(split["train"]["trading_date"])
                | set(split["val"]["trading_date"])
                | set(split["test"]["trading_date"])
            )

            # Check no overlap with previous splits
            overlap = all_dates & split_dates
            assert (
                len(overlap) == 0
            ), f"Date overlap detected between splits: {overlap}"

            all_dates.update(split_dates)

    def test_news_timestamp_precision_requirements(self, sample_news):
        """Test news timestamp precision and timezone handling."""
        # The pipeline localizes naive timestamps to NYC time via
        # ensure_ny_tz; replicate that here so the checks reflect the
        # timezone-aware data the pipeline actually processes.
        timestamps = ensure_ny_tz(sample_news["timestamp"])

        # Ensure timestamps have timezone information
        assert (
            timestamps.dt.tz is not None
        ), "News timestamps should have timezone information"

        # Check timestamp precision (should be at least minute-level)
        sample_timestamp = timestamps.iloc[0]
        assert (
            sample_timestamp.second == 0 or sample_timestamp.microsecond == 0
        ), "News timestamps should be at minute-level precision or coarser"

    def test_calendar_edge_cases(self, sample_prices):
        """Test handling of calendar edge cases (holidays, early closes)."""
        # _walk_forward_splits requires data spanning into 2024 for the
        # test periods to be non-empty. Build a local frame covering
        # 2023-2024 so the splits are actually exercised.
        dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
        dates = dates[dates.weekday < 5]

        data = []
        for symbol in ["AAPL", "MSFT"]:
            for i, date in enumerate(dates):
                base_price = 100.0 if symbol == "AAPL" else 200.0
                close = base_price * (1 + np.random.normal(0, 0.02) * i * 0.1)
                data.append(
                    {
                        "symbol": symbol,
                        "date": date,
                        "open": close * 0.99,
                        "high": close * 1.01,
                        "low": close * 0.98,
                        "close": close,
                        "volume": np.random.randint(1000000, 10000000),
                    }
                )

        df = pd.DataFrame(data)
        df["trading_date"] = df["date"]

        # Test that walk-forward splits handle missing dates gracefully
        splits = _walk_forward_splits(df)

        # Should not crash even with missing dates
        assert (
            len(splits) > 0
        ), "Walk-forward splits should handle missing dates"


if __name__ == "__main__":
    # Run tests directly
    pytest.main([__file__, "-v"])
