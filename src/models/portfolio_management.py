"""Paleologo Position Sizing - Correct Implementation.

This implements the actual heuristics from Giuseppe Paleologo's
"Advanced Portfolio Management: A Quant's Guide for Fundamental Investors".

Key heuristics from Chapter 6:
1. Proportional sizing (alpha * sign)
2. Risk parity sizing (alpha / volatility)
3. Mean-variance sizing (alpha / variance)
4. Volatility scaling for risk management
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PaleologoConfig:
    """Configuration for Paleologo position sizing heuristics."""

    # Sizing method (from Paleologo Chapter 6)
    sizing_method: str = (
        "risk_parity"  # Options: proportional, risk_parity, mean_variance
    )

    # Risk management parameters
    max_position_size: float = 0.3  # Maximum single position size (30%)
    target_leverage: float = 1.0  # Target portfolio leverage
    volatility_lookback: int = 20  # Days for volatility calculation

    # Confidence filtering (minimum conviction)
    min_confidence_threshold: float = 0.55
    confidence_scaling: bool = True  # Scale by prediction confidence

    # Risk parity parameters
    volatility_scaling: bool = True  # Apply 1/vol scaling
    max_vol_scaling: float = 2.0  # Max volatility adjustment factor

    # Mean-variance parameters
    variance_shrinkage: float = (
        0.75  # Shrinkage factor for variance estimation
    )
    use_factor_model: bool = False  # Use factor risk model if available


class PaleologoPositionSizer:
    """Implements Paleologo's position sizing heuristics from Chapter 6."""

    def __init__(self, config: PaleologoConfig) -> None:
        self.config = config
        self._volatility_cache: dict[str, float] = {}

    def calculate_position_sizes(
        self,
        predictions: pd.Series,
        probabilities: pd.DataFrame,
        returns: pd.Series,
        trading_dates: pd.Series,
    ) -> pd.Series:
        """Calculate position sizes using Paleologo heuristics.

        Args:
            predictions: Predicted class labels (0=Down, 1=Neutral, 2=Up)
            probabilities: Prediction probabilities for confidence scoring
            returns: Historical returns for volatility calculation
            trading_dates: Trading dates for portfolio grouping

        Returns:
            Series of position sizes following Paleologo heuristics
        """
        logger.info(
            "Calculating positions using %s heuristic...",
            self.config.sizing_method,
        )

        # Step 1: Convert predictions to alpha signals
        alpha_signals = self._predictions_to_alpha(predictions, probabilities)

        # Step 2: Apply confidence filtering
        confidence_scores = self._extract_confidence(
            probabilities, predictions
        )
        valid_signals = alpha_signals * (
            confidence_scores >= self.config.min_confidence_threshold
        )

        # Step 3: Calculate position sizes using selected heuristic
        if self.config.sizing_method == "proportional":
            positions = self._proportional_sizing(valid_signals)
        elif self.config.sizing_method == "risk_parity":
            positions = self._risk_parity_sizing(
                valid_signals, returns, trading_dates
            )
        elif self.config.sizing_method == "mean_variance":
            positions = self._mean_variance_sizing(
                valid_signals, returns, trading_dates
            )
        else:
            raise ValueError(
                f"Unknown sizing method: {self.config.sizing_method}"
            )

        # Step 4: Apply position limits and per-date normalization
        positions = self._apply_position_limits(positions)
        positions = self._normalize_portfolio(positions, trading_dates)
        positions = self._apply_position_limits(positions)

        logger.info(
            f"Generated {len(positions)} positions using Paleologo heuristics"
        )
        return positions

    def _predictions_to_alpha(
        self, predictions: pd.Series, probabilities: pd.DataFrame
    ) -> pd.Series:
        """Convert class predictions to alpha signals.

        Paleologo approach: Map predictions to expected returns/signals.
        - Down (0) -> Negative alpha
        - Neutral (1) -> Zero alpha
        - Up (2) -> Positive alpha

        Can be enhanced with probability-weighted alpha.
        """
        # Basic mapping: Down=-1, Neutral=0, Up=+1
        alpha_map = {0: -1.0, 1: 0.0, 2: 1.0}
        alpha_signals = predictions.map(alpha_map).fillna(0.0)

        # Optional: Probability-weighted alpha for more nuanced signals
        if self.config.confidence_scaling and probabilities is not None:
            for idx in predictions.index:
                pred = predictions.loc[idx]
                if (
                    pred in probabilities.columns
                    and idx in probabilities.index
                ):
                    prob = probabilities.loc[idx, pred]
                    # Scale alpha by confidence strength
                    alpha_signals.loc[idx] *= prob

        return alpha_signals

    def _extract_confidence(
        self, probabilities: pd.DataFrame, predictions: pd.Series
    ) -> pd.Series:
        """Extract confidence scores from prediction probabilities."""
        confidence = pd.Series(index=predictions.index, dtype=float)

        for i, (idx, pred_class) in enumerate(predictions.items()):
            if (
                pred_class in probabilities.columns
                and idx in probabilities.index
            ):
                confidence.iloc[i] = probabilities.loc[idx, pred_class]
            else:
                confidence.iloc[i] = 0.5  # Default confidence

        return confidence.fillna(0.5)

    def _confidence_based_sizing(
        self, predictions: pd.Series, confidence: pd.Series
    ) -> pd.Series:
        """Size positions based on prediction confidence.

        Applies Paleologo's minimum conviction heuristic: positions
        are zeroed out when confidence falls below the configured
        threshold, and scaled by confidence otherwise.

        Args:
            predictions: Predicted class labels (0=Down, 1=Neutral, 2=Up)
            confidence: Confidence scores in [0, 1] for each prediction

        Returns:
            Series of position sizes filtered by confidence threshold
        """
        alpha_map = {0: -1.0, 1: 0.0, 2: 1.0}
        alpha_signals = predictions.map(alpha_map).fillna(0.0)

        valid_mask = confidence >= self.config.min_confidence_threshold
        return alpha_signals * valid_mask

    def _apply_volatility_scaling(
        self, positions: pd.Series, volatilities: pd.Series
    ) -> pd.Series:
        """Scale positions by inverse volatility (risk parity principle).

        Higher volatility assets receive smaller positions, lower
        volatility assets receive larger positions. The scaling factor
        is capped at ``max_vol_scaling`` to prevent extreme adjustments.

        Args:
            positions: Raw position sizes
            volatilities: Per-asset volatility estimates

        Returns:
            Volatility-scaled position sizes
        """
        median_vol = volatilities.median()
        vol_scaling = median_vol / volatilities
        vol_scaling = vol_scaling.clip(upper=self.config.max_vol_scaling)
        return positions * vol_scaling

    def _proportional_sizing(self, alpha_signals: pd.Series) -> pd.Series:
        """Proportional sizing: position proportional to alpha.

        Paleologo's simplest heuristic - allocate in proportion
        to signal strength.
        """
        return alpha_signals.copy()

    def _risk_parity_sizing(
        self,
        alpha_signals: pd.Series,
        returns: pd.Series,
        trading_dates: pd.Series,
    ) -> pd.Series:
        """Risk parity sizing: position ∝ alpha / volatility.

        Implements Paleologo's risk parity principle:
        - Higher volatility assets get smaller positions
        - Lower volatility assets get larger positions
        """
        # Calculate volatilities
        volatilities = self._calculate_volatilities(returns, trading_dates)

        # Risk parity: alpha / volatility
        positions = alpha_signals / volatilities

        # Apply volatility scaling limits
        if self.config.volatility_scaling:
            median_vol = volatilities.median()
            vol_scaling = median_vol / volatilities
            vol_scaling = vol_scaling.clip(upper=self.config.max_vol_scaling)
            positions *= vol_scaling

        return positions

    def _mean_variance_sizing(
        self,
        alpha_signals: pd.Series,
        returns: pd.Series,
        trading_dates: pd.Series,
    ) -> pd.Series:
        """Mean-variance sizing: position ∝ alpha / variance.

        Implements Paleologo's MV optimization with shrinkage:
        - Uses variance instead of volatility for more aggressive sizing
        - Applies shrinkage to stabilize variance estimates
        """
        # Calculate variances (volatility squared)
        volatilities = self._calculate_volatilities(returns, trading_dates)
        variances = volatilities**2

        # Apply shrinkage to variance estimates
        if self.config.variance_shrinkage < 1.0:
            global_variance = variances.mean()
            variances = (
                self.config.variance_shrinkage * variances
                + (1 - self.config.variance_shrinkage) * global_variance
            )

        # Mean-variance: alpha / variance
        positions = alpha_signals / variances

        return positions

    def _calculate_volatilities(
        self, returns: pd.Series, trading_dates: pd.Series
    ) -> pd.Series:
        """Calculate rolling volatilities for risk adjustment."""
        volatilities = pd.Series(index=returns.index, dtype=float)

        for date in trading_dates.unique():
            date_mask = trading_dates.to_numpy() == date
            date_returns = returns.iloc[date_mask]

            if len(date_returns) >= self.config.volatility_lookback:
                rolling_vol = (
                    date_returns.rolling(
                        window=self.config.volatility_lookback
                    )
                    .std()
                    .shift(1)
                )
                volatilities.iloc[date_mask] = rolling_vol.fillna(
                    rolling_vol.mean()
                )
            else:
                # Use median volatility from dates that had enough data,
                # or a conservative default. Do NOT use current day's returns.
                if not volatilities.dropna().empty:
                    fallback_vol = volatilities.median()
                else:
                    fallback_vol = 0.02  # Conservative default (2% daily vol)
                volatilities.iloc[date_mask] = fallback_vol

        # Handle edge cases
        volatilities = volatilities.fillna(volatilities.median())
        volatilities = volatilities.replace(0, volatilities.median())

        return volatilities

    def _apply_position_limits(self, positions: pd.Series) -> pd.Series:
        """Apply Paleologo's position size constraints."""
        # Apply maximum position size limits
        limited = positions.clip(
            lower=-self.config.max_position_size,
            upper=self.config.max_position_size,
        )

        # Filter tiny positions
        min_size = self.config.max_position_size * 0.1  # 10% of max as minimum
        limited[limited.abs() < min_size] = 0.0

        return limited

    def _normalize_portfolio(
        self,
        positions: pd.Series,
        trading_dates: pd.Series,
        confidence: pd.Series | None = None,
    ) -> pd.Series:
        """Normalize positions to target leverage per rebalancing date.

        Each trading date's portfolio is independently scaled so that
        the total absolute exposure equals ``target_leverage``. Dates
        with no active positions are left unchanged.

        Args:
            positions: Position sizes to normalize
            trading_dates: Trading date labels for portfolio grouping
            confidence: Optional confidence scores (accepted for API
                compatibility but not used in normalization)

        Returns:
            Per-date normalized position sizes
        """
        if len(positions) == 0:
            return positions

        normalized_values = positions.to_numpy().astype(float).copy()

        for date in trading_dates.unique():
            date_mask = trading_dates.to_numpy() == date
            date_positions = normalized_values[date_mask]
            current_leverage = np.abs(date_positions).sum()

            if current_leverage > 0:
                scaling_factor = self.config.target_leverage / current_leverage
                normalized_values[date_mask] = date_positions * scaling_factor

        return pd.Series(normalized_values, index=positions.index)


def calculate_strategy_returns_with_paleologo(
    y_true: pd.Series,
    predictions: pd.Series,
    probabilities: pd.DataFrame,
    trading_dates: pd.Series,
    config: PaleologoConfig,
) -> pd.Series:
    """Calculate strategy returns using Paleologo position sizing.

    Args:
        y_true: Actual returns
        predictions: Predicted class labels
        probabilities: Prediction probabilities
        trading_dates: Trading dates for portfolio grouping
        config: Paleologo configuration

    Returns:
        Series of strategy returns with proper Paleologo sizing
    """
    # Initialize position sizer
    sizer = PaleologoPositionSizer(config)

    # Calculate position sizes
    positions = sizer.calculate_position_sizes(
        predictions, probabilities, y_true, trading_dates
    )

    # Ensure index alignment
    if not positions.index.equals(y_true.index):
        positions = positions.reindex(y_true.index, fill_value=0.0)

    # Handle NaN values
    positions = positions.fillna(0.0)
    y_true = y_true.fillna(0.0)

    # Calculate strategy returns
    strategy_returns = positions * y_true

    return strategy_returns


def create_paleologo_config(
    sizing_method: str = "risk_parity",
    max_position_size: float = 0.3,
    target_leverage: float = 1.0,
    min_confidence: float = 0.55,
) -> PaleologoConfig:
    """Create a Paleologo configuration with sensible defaults."""
    return PaleologoConfig(
        sizing_method=sizing_method,
        max_position_size=max_position_size,
        target_leverage=target_leverage,
        min_confidence_threshold=min_confidence,
        confidence_scaling=True,
        volatility_scaling=True,
        variance_shrinkage=0.75,
    )
