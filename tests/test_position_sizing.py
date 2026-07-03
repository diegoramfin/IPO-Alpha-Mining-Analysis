"""Test position sizing implementation and portfolio constraints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.portfolio_management import (
    PaleologoConfig, PaleologoPositionSizer,
    calculate_strategy_returns_with_paleologo, create_paleologo_config)


class TestPositionSizing:
    """Test Paleologo position sizing implementation."""

    def setup_method(self) -> None:
        """Set up test data and configuration."""
        # Create sample data
        np.random.seed(42)
        n_samples = 100

        self.trading_dates = pd.Series(
            pd.date_range("2023-01-01", periods=n_samples, freq="D")
        )

        # Create predictions (0=Down, 1=Neutral, 2=Up)
        self.predictions = pd.Series(
            np.random.choice([0, 1, 2], size=n_samples),
            index=self.trading_dates,
        )

        # Create probabilities with varying confidence
        self.probabilities = pd.DataFrame(
            np.random.dirichlet([1, 1, 1], size=n_samples),
            index=self.trading_dates,
            columns=[0, 1, 2],
        )

        # Make some predictions more confident
        for i in range(n_samples):
            pred_class = self.predictions.iloc[i]
            # Increase probability of predicted class
            self.probabilities.iloc[i, pred_class] += 0.2
            # Renormalize
            self.probabilities.iloc[i] = (
                self.probabilities.iloc[i] / self.probabilities.iloc[i].sum()
            )

        # Create returns with realistic volatility
        self.returns = pd.Series(
            np.random.normal(0, 0.02, size=n_samples), index=self.trading_dates
        )

        # Default configuration
        self.config = PaleologoConfig(
            min_confidence_threshold=0.4,  # Lower for test data
            max_position_size=0.5,
            target_leverage=1.0,
        )

        self.sizer = PaleologoPositionSizer(self.config)

    def test_confidence_extraction(self) -> None:
        """Test confidence score extraction from probabilities."""
        confidence = self.sizer._extract_confidence(
            self.probabilities, self.predictions
        )

        # Confidence should be between 0 and 1
        assert confidence.min() >= 0.0
        assert confidence.max() <= 1.0

        # Higher confidence for predicted class
        assert confidence.mean() > 0.4  # Should be above random

    def test_confidence_based_sizing(self) -> None:
        """Test confidence-based position sizing."""
        confidence = pd.Series(
            np.random.uniform(0.3, 0.9, size=len(self.predictions)),
            index=self.predictions.index,
        )

        positions = self.sizer._confidence_based_sizing(
            self.predictions, confidence
        )

        # Positions should respect confidence threshold
        low_conf_mask = confidence < self.config.min_confidence_threshold
        assert positions[low_conf_mask].abs().max() < 1e-6  # Should be ~0

        # High confidence should have non-zero positions
        high_conf_mask = confidence >= self.config.min_confidence_threshold
        assert positions[high_conf_mask].abs().sum() > 0

    def test_volatility_scaling(self) -> None:
        """Test volatility-based position scaling."""
        positions = pd.Series(np.random.uniform(-0.3, 0.3, size=50))
        volatilities = pd.Series(np.random.uniform(0.01, 0.05, size=50))

        scaled = self.sizer._apply_volatility_scaling(positions, volatilities)

        # Higher volatility should lead to smaller positions
        high_vol_mask = volatilities > volatilities.median()
        low_vol_mask = volatilities <= volatilities.median()

        high_vol_reduction = (
            scaled[high_vol_mask].abs().mean()
            / positions[high_vol_mask].abs().mean()
        )
        low_vol_reduction = (
            scaled[low_vol_mask].abs().mean()
            / positions[low_vol_mask].abs().mean()
        )

        assert high_vol_reduction <= low_vol_reduction

    def test_position_limits(self) -> None:
        """Test position size limits."""
        positions = pd.Series([0.6, -0.7, 0.1, -0.02, 0.8])

        limited = self.sizer._apply_position_limits(positions)

        # Should respect maximum position size
        assert limited.abs().max() <= self.config.max_position_size

        # Should filter small positions (min_size = 10% of max)
        min_size = self.config.max_position_size * 0.1
        small_positions = limited[limited.abs() < min_size]
        assert small_positions.abs().sum() < 1e-6

    def test_portfolio_normalization(self) -> None:
        """Test portfolio constraint normalization."""
        # Create positions for multiple dates
        dates = pd.date_range("2023-01-01", periods=10, freq="D")
        positions = pd.Series(
            np.random.uniform(-0.4, 0.4, size=100),
            index=pd.MultiIndex.from_product([dates, range(10)]),
        )
        trading_dates = pd.Series(dates.repeat(10), index=positions.index)
        confidence = pd.Series(
            np.random.uniform(0.5, 0.9, size=100), index=positions.index
        )

        normalized = self.sizer._normalize_portfolio(
            positions, trading_dates, confidence
        )

        # Check daily exposure constraint
        for date in dates:
            date_mask = trading_dates == date
            daily_exposure = normalized[date_mask].abs().sum()
            assert abs(daily_exposure - self.config.target_leverage) < 1e-6

    def test_full_position_sizing_pipeline(self) -> None:
        """Test complete position sizing pipeline."""
        positions = self.sizer.calculate_position_sizes(
            self.predictions,
            self.probabilities,
            self.returns,
            self.trading_dates,
        )

        # Positions should be finite
        assert np.isfinite(positions).all()

        # Should respect maximum position size
        assert positions.abs().max() <= self.config.max_position_size

        # Should have some non-zero positions
        assert positions.abs().sum() > 0

    def test_strategy_returns_calculation(self) -> None:
        """Test strategy returns calculation with position sizing."""
        strategy_returns = calculate_strategy_returns_with_paleologo(
            y_true=self.returns,
            predictions=self.predictions,
            probabilities=self.probabilities,
            trading_dates=self.trading_dates,
            config=self.config,
        )

        # Returns should be finite
        assert np.isfinite(strategy_returns).all()

        # Should have same index as inputs
        assert strategy_returns.index.equals(self.returns.index)

        # Strategy returns should be different from simple returns
        assert not strategy_returns.equals(self.returns)

    def test_portfolio_constraint_validation(self) -> None:
        """Test that portfolio constraints are satisfied."""
        # Create test data with multiple trades per day
        n_days = 20
        trades_per_day = 5
        total_samples = n_days * trades_per_day

        dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
        trading_dates = pd.Series(
            dates.repeat(trades_per_day), index=range(total_samples)
        )

        # Use only Up/Down predictions (no Neutral) so every position
        # produces a non-zero alpha signal
        predictions = pd.Series(
            np.random.choice([0, 2], size=total_samples),
            index=range(total_samples),
        )

        probabilities = pd.DataFrame(
            np.random.dirichlet([1, 1, 1], size=total_samples),
            index=range(total_samples),
            columns=[0, 1, 2],
        )

        # Set high confidence for predicted class so all positions
        # survive the confidence threshold
        for i in range(total_samples):
            pred_class = predictions.iloc[i]
            probabilities.iloc[i] = 0.1
            probabilities.iloc[i, pred_class] = 0.8

        returns = pd.Series(
            np.random.normal(0, 0.02, size=total_samples),
            index=range(total_samples),
        )

        # Calculate positions (predictions first, then probabilities)
        positions = self.sizer.calculate_position_sizes(
            predictions, probabilities, returns, trading_dates
        )

        # Validate daily constraints
        for date in dates:
            date_mask = trading_dates == date
            daily_positions = positions[date_mask]

            # Check that positions sum to target exposure
            daily_exposure = daily_positions.abs().sum()

            # Skip dates with no active positions (all filtered out)
            if daily_exposure == 0:
                continue

            # Allow small tolerance for numerical precision
            assert abs(daily_exposure - self.config.target_leverage) < 1e-6, (
                f"Date {date}: exposure {daily_exposure:.6f} "
                f"!= target {self.config.target_leverage}"
            )

            # Check individual position limits
            assert (
                daily_positions.abs().max()
                <= self.config.max_position_size + 1e-6
            )


def test_create_paleologo_sizer() -> None:
    """Test factory function for creating position sizer."""
    config = create_paleologo_config(
        min_confidence=0.6, max_position_size=0.2, target_leverage=0.8
    )
    sizer = PaleologoPositionSizer(config)

    assert isinstance(sizer, PaleologoPositionSizer)
    assert sizer.config.min_confidence_threshold == 0.6
    assert sizer.config.max_position_size == 0.2
    assert sizer.config.target_leverage == 0.8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
