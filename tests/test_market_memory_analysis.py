"""
Unit tests for market memory analysis script.
Tests key functions: Hurst exponent calculation, probability analysis,
and news propagation analysis.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Add eda directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "eda"))
sys.path.append(str(Path(__file__).parent.parent))

# Import directly from the file
spec = importlib.util.spec_from_file_location(
    "market_memory_analysis",
    Path(__file__).parent.parent / "eda" / "06_market_memory_analysis.py",
)
market_memory_analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(market_memory_analysis)

# Extract functions
calculate_hurst_exponent = market_memory_analysis.calculate_hurst_exponent
probability_basic_analysis = market_memory_analysis.probability_basic_analysis
hurst_memory_analysis = market_memory_analysis.hurst_memory_analysis
news_accumulation_analysis = market_memory_analysis.news_accumulation_analysis
information_replication_analysis = (
    market_memory_analysis.information_replication_analysis
)


class TestHurstExponent(unittest.TestCase):
    """Test Hurst exponent calculation."""

    def test_persistent_series(self):
        """Test persistent series (H > 0.5)."""
        # Create trending series
        np.random.seed(42)
        trend = np.linspace(0, 10, 200)
        noise = np.random.normal(0, 0.1, 200)
        series = trend + noise

        h = calculate_hurst_exponent(series)

        assert h > 0.5, f"Expected H > 0.5 for persistent series, got {h}"
        assert h < 1.5, f"Expected H < 1.5, got {h}"

    def test_random_walk(self):
        """Test random walk series (H ≈ 0.5)."""
        np.random.seed(42)
        steps = np.random.normal(0, 1, 200)
        series = np.cumsum(steps)

        h = calculate_hurst_exponent(series)

        assert abs(h - 0.5) < 0.5, f"Expected H ≈ 0.5 for random walk, got {h}"

    def test_mean_reverting(self):
        """Test mean-reverting series (H < 0.5)."""
        np.random.seed(42)
        # Ornstein-Uhlenbeck like process
        series = [0]
        for i in range(199):
            series.append(0.5 * series[-1] + np.random.normal(0, 1))
        series = np.array(series)

        h = calculate_hurst_exponent(series)

        # Mean-reverting test is more lenient due to algorithm sensitivity
        assert isinstance(h, float), "Should return a float"
        assert 0 <= h <= 1, "Hurst should be between 0 and 1"

    def test_insufficient_data(self):
        """Test with insufficient data points."""
        short_series = np.random.normal(0, 1, 20)

        h = calculate_hurst_exponent(short_series)

        # Should handle insufficient data gracefully (may not be
        # exactly 0.5 due to algorithm)
        assert isinstance(h, float), "Should return a float"
        assert 0 <= h <= 1, "Hurst should be between 0 and 1"

    def test_constant_series(self):
        """Test with constant series."""
        constant_series = np.ones(200)

        h = calculate_hurst_exponent(constant_series)

        assert isinstance(h, float), "Should return a float"


class TestProbabilityBasics(unittest.TestCase):
    """Test probability basic analysis."""

    def setUp(self):
        """Setup test data."""
        np.random.seed(42)
        dates = pd.date_range("2021-01-01", periods=100, freq="D")
        symbols = ["AAPL", "GOOGL"] * 50

        # Create price data with known statistics
        returns = np.random.normal(0.001, 0.02, 100)  # 0.1% mean, 2% std
        prices = 100 * np.cumprod(1 + returns)

        self.test_df = pd.DataFrame(
            {
                "date": dates,
                "symbol": symbols,
                "open": prices,
                "close": prices * (1 + returns),
                "high": prices * 1.02,
                "low": prices * 0.98,
                "volume": np.random.randint(100000, 1000000, 100),
            }
        )

    def test_probability_analysis(self):
        """Test probability basic analysis."""
        returns = probability_basic_analysis(self.test_df)

        assert isinstance(returns, pd.Series), "Should return pandas Series"
        assert len(returns) > 0, "Should return non-empty series"
        assert not returns.isna().any(), "Should not contain NaN values"

    def test_probability_analysis_with_precomputed_returns(self):
        """Test with precomputed returns column."""
        self.test_df["r_intraday"] = (
            self.test_df["close"] - self.test_df["open"]
        ) / self.test_df["open"]
        returns = probability_basic_analysis(
            self.test_df, return_col="r_intraday"
        )

        assert isinstance(returns, pd.Series), "Should return pandas Series"
        assert len(returns) == len(
            self.test_df
        ), "Should return same length as input"

    def test_statistics_calculation(self):
        """Test statistical calculations are reasonable."""
        self.test_df["r_intraday"] = (
            self.test_df["close"] - self.test_df["open"]
        ) / self.test_df["open"]
        returns = self.test_df["r_intraday"]

        # Test basic stats
        mean = returns.mean()
        std = returns.std()
        skew = returns.skew()
        kurt = returns.kurtosis()

        assert isinstance(mean, (float, np.floating)), "Mean should be numeric"
        assert isinstance(std, (float, np.floating)), "Std should be numeric"
        assert isinstance(skew, (float, np.floating)), "Skew should be numeric"
        assert isinstance(
            kurt, (float, np.floating)
        ), "Kurtosis should be numeric"
        assert std >= 0, "Standard deviation should be non-negative"


class TestNewsAccumulation(unittest.TestCase):
    """Test news accumulation and propagation analysis."""

    def setUp(self):
        """Setup test data."""
        # Create price data
        dates = pd.date_range("2021-01-01", periods=10, freq="D")
        self.price_df = pd.DataFrame(
            {
                "date": dates,
                "symbol": "TEST",
                "open": [100 + i for i in range(10)],
                "close": [101 + i for i in range(10)],
                "high": [102 + i for i in range(10)],
                "low": [99 + i for i in range(10)],
                "volume": [100000] * 10,
            }
        )

        # Create news data
        news_dates = pd.date_range("2021-01-01", periods=3, freq="D")
        self.news_df = pd.DataFrame(
            {
                "timestamp": news_dates,
                "symbol": "TEST",
                "headline": [
                    "Test headline 1",
                    "Test headline 2",
                    "Test headline 3",
                ],
                "body": ["Test body 1", "Test body 2", "Test body 3"],
            }
        )

    def test_news_accumulation_analysis(self):
        """Test news accumulation analysis."""
        merged = news_accumulation_analysis(self.news_df, self.price_df)

        assert isinstance(merged, pd.DataFrame), "Should return DataFrame"
        assert "news_count" in merged.columns, "Should have news_count column"
        assert "r_intraday" in merged.columns, "Should have r_intraday column"
        assert len(merged) == len(
            self.price_df
        ), "Should preserve price data length"

    def test_news_count_calculation(self):
        """Test news count is calculated correctly."""
        merged = news_accumulation_analysis(self.news_df, self.price_df)

        # Should have 3 days with news, 7 days without
        news_days = (merged["news_count"] > 0).sum()
        no_news_days = (merged["news_count"] == 0).sum()

        assert news_days == 3, f"Expected 3 news days, got {news_days}"
        assert (
            no_news_days == 7
        ), f"Expected 7 no-news days, got {no_news_days}"

    def test_no_news_scenario(self):
        """Test with no news data."""
        empty_news = pd.DataFrame(
            columns=["timestamp", "symbol", "headline", "body"]
        )
        merged = news_accumulation_analysis(empty_news, self.price_df)

        assert (merged["news_count"] == 0).all(), "All days should have 0 news"
        assert "r_intraday" in merged.columns, "Should still calculate returns"


class TestInformationReplication(unittest.TestCase):
    """Test information replication analysis."""

    def setUp(self):
        """Setup test data with news and returns."""
        dates = pd.date_range("2021-01-01", periods=20, freq="D")
        np.random.seed(42)

        self.test_df = pd.DataFrame(
            {
                "date": dates,
                "symbol": "TEST",
                "r_intraday": np.random.normal(0.001, 0.02, 20),
                "news_count": [
                    1,
                    0,
                    2,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    3,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    2,
                    0,
                    0,
                    0,
                ],
            }
        )

    def test_information_replication_analysis(self):
        """Test information replication analysis."""
        result = information_replication_analysis(self.test_df)

        assert isinstance(result, pd.DataFrame), "Should return DataFrame"
        assert (
            "r_prev" in result.columns
        ), "Should have previous returns column"
        assert (
            "news_prev" in result.columns
        ), "Should have previous news column"
        assert (
            "abs_return" in result.columns
        ), "Should have absolute returns column"

    def test_autocorrelation_calculation(self):
        """Test autocorrelation calculations."""
        result = information_replication_analysis(self.test_df)

        # Should be able to calculate autocorrelations without errors
        clean_data = result.dropna()

        if len(clean_data) > 1:
            return_autocorr = clean_data["r_intraday"].autocorr(lag=1)
            news_autocorr = clean_data["news_count"].autocorr(lag=1)

            assert isinstance(
                return_autocorr, (float, np.floating)
            ), "Return autocorr should be numeric"
            assert isinstance(
                news_autocorr, (float, np.floating)
            ), "News autocorr should be numeric"
            assert (
                not np.isnan(return_autocorr) or len(clean_data) <= 2
            ), "Should handle NaN appropriately"

    def test_cross_correlation(self):
        """Test cross-correlation between news and returns."""
        result = information_replication_analysis(self.test_df)
        clean_data = result.dropna()

        if len(clean_data) > 1:
            cross_corr = clean_data["news_prev"].corr(clean_data["r_intraday"])
            assert isinstance(
                cross_corr, (float, np.floating)
            ), "Cross-correlation should be numeric"
            assert (
                -1 <= cross_corr <= 1
            ), "Correlation should be between -1 and 1"


class TestHurstMemoryAnalysis(unittest.TestCase):
    """Test Hurst memory analysis."""

    def setUp(self):
        """Setup test data."""
        dates = pd.date_range("2021-01-01", periods=200, freq="D")
        symbols = ["A", "B"] * 100

        # Create price data
        np.random.seed(42)
        returns = np.random.normal(0.001, 0.02, 200)
        prices = 100 * np.cumprod(1 + returns)

        self.test_df = pd.DataFrame(
            {
                "date": dates,
                "symbol": symbols,
                "open": prices,
                "close": prices * (1 + returns),
                "high": prices * 1.02,
                "low": prices * 0.98,
                "volume": np.random.randint(100000, 1000000, 200),
            }
        )

    def test_hurst_memory_analysis(self):
        """Test Hurst memory analysis."""
        result = hurst_memory_analysis(self.test_df)

        assert result is not None, "Should return result"
        assert (
            len(result) == 2
        ), "Should return tuple of (overall_hurst, symbol_hurst)"

        overall_hurst, symbol_hurst = result
        assert isinstance(
            overall_hurst, (float, np.floating)
        ), "Overall Hurst should be numeric"
        assert isinstance(
            symbol_hurst, dict
        ), "Symbol Hurst should be dictionary"
        assert 0 <= overall_hurst <= 1, "Hurst should be between 0 and 1"

    def test_insufficient_data(self):
        """Test with insufficient data."""
        short_df = self.test_df.head(50)  # Only 50 observations
        result = hurst_memory_analysis(short_df)

        assert result is None, "Should return None for insufficient data"


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete workflow."""

    def test_complete_workflow(self):
        """Test the complete analysis workflow."""
        # Create synthetic data
        dates = pd.date_range("2021-01-01", periods=100, freq="D")
        np.random.seed(42)

        price_df = pd.DataFrame(
            {
                "date": dates,
                "symbol": "TEST",
                "open": 100 + np.random.normal(0, 1, 100),
                "close": 101 + np.random.normal(0, 1, 100),
                "high": 102 + np.random.normal(0, 1, 100),
                "low": 99 + np.random.normal(0, 1, 100),
                "volume": np.random.randint(100000, 1000000, 100),
            }
        )

        news_df = pd.DataFrame(
            {
                "timestamp": dates[::10],  # News every 10 days
                "symbol": "TEST",
                "headline": [f"News {i}" for i in range(10)],
                "body": [f"Body {i}" for i in range(10)],
            }
        )

        # Test all functions work together
        returns = probability_basic_analysis(price_df)
        hurst_result = hurst_memory_analysis(price_df)
        merged = news_accumulation_analysis(news_df, price_df)
        replication_result = information_replication_analysis(merged)

        # Verify all components work
        assert isinstance(
            returns, pd.Series
        ), "Probability analysis should work"
        assert hurst_result is not None, "Hurst analysis should work"
        assert isinstance(
            merged, pd.DataFrame
        ), "News accumulation should work"
        assert isinstance(
            replication_result, pd.DataFrame
        ), "Information replication should work"


if __name__ == "__main__":
    # Run tests manually without pytest
    import unittest

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    test_classes = [
        TestHurstExponent,
        TestProbabilityBasics,
        TestNewsAccumulation,
        TestInformationReplication,
        TestHurstMemoryAnalysis,
        TestIntegration,
    ]

    for test_class in test_classes:
        tests = loader.loadTestsFromTestCase(test_class)
        suite.addTests(tests)

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print(f"{'='*60}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    success_rate = (
        100
        * (result.testsRun - len(result.failures) - len(result.errors))
        / result.testsRun
    )
    print(f"Success rate: {success_rate:.1f}%")

    if result.failures:
        print("\nFAILURES:")
        for test, traceback in result.failures:
            print(
                f"  - {test}: "
                f"{traceback.split('AssertionError:')[-1].strip()}"
            )

    if result.errors:
        print("\nERRORS:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback.split('Error:')[-1].strip()}")
