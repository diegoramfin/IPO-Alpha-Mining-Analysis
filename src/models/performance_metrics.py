from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)

logger = logging.getLogger(__name__)


def regression_to_strategy_returns(
    y_true: pd.Series,
    y_pred: pd.Series,
    trading_dates: pd.Series = None,
    threshold: float = 0.0,
) -> pd.Series:
    """Convert predictions into a long/short return series with portfolio allocation.

    Decision is made at open; we take position based on predicted sign of r_OC.

    Args:
        y_true: Actual returns
        y_pred: Predicted returns
        trading_dates: Trading dates for each event. If provided, uses equal-weight
                      portfolio allocation (1/N per day). If None, uses full position (1.0).
        threshold: Threshold for binary classification

    Returns:
        Series of strategy returns with proper position sizing
    """
    # Binary direction: long (+1) or short (-1)
    direction = np.where(y_pred.to_numpy() > threshold, 1.0, -1.0)

    # Apply portfolio allocation if trading_dates provided
    if trading_dates is not None:
        # Count trades per day
        trades_per_day = trading_dates.map(trading_dates.value_counts())

        # Equal weight allocation: 1.0 / N trades per day
        # This ensures total daily exposure = 1.0
        position_size = 1.0 / trades_per_day.to_numpy()

        # Position = direction × size
        pos = direction * position_size
    else:
        # Legacy behavior: full position size
        pos = direction

    return pd.Series(pos, index=y_true.index) * y_true


def calculate_r2(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calculate R² (coefficient of determination) for regression predictions.

    Args:
        y_true: Actual values
        y_pred: Predicted values

    Returns:
        R² score (1.0 is perfect, 0.0 means no better than mean, negative means worse than mean)
    """
    y_true = y_true.dropna()
    y_pred = y_pred.loc[y_true.index]

    if len(y_true) == 0 or len(y_pred) == 0:
        return float("nan")

    return float(r2_score(y_true, y_pred))


def calculate_rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calculate RMSE (Root Mean Squared Error) for regression predictions.

    Args:
        y_true: Actual values
        y_pred: Predicted values

    Returns:
        RMSE score (lower is better, 0.0 is perfect)
    """
    y_true = y_true.dropna()
    y_pred = y_pred.loc[y_true.index]

    if len(y_true) == 0 or len(y_pred) == 0:
        return float("nan")

    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def calculate_mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calculate MAE (Mean Absolute Error) for regression predictions.

    Args:
        y_true: Actual values
        y_pred: Predicted values

    Returns:
        MAE score (lower is better, 0.0 is perfect)
    """
    y_true = y_true.dropna()
    y_pred = y_pred.loc[y_true.index]

    if len(y_true) == 0 or len(y_pred) == 0:
        return float("nan")

    return float(mean_absolute_error(y_true, y_pred))


def calculate_ic(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calculate Information Coefficient (Spearman rank correlation).

    IC measures the rank correlation between predictions and actuals.
    Common in quantitative finance for signal quality assessment.

    Args:
        y_true: Actual values
        y_pred: Predicted values

    Returns:
        IC score (-1 to 1, higher is better)
    """
    y_true = y_true.dropna()
    y_pred = y_pred.loc[y_true.index]

    if len(y_true) < 2 or len(y_pred) < 2:
        return float("nan")

    try:
        ic, _ = spearmanr(y_true, y_pred)
        return float(ic) if not np.isnan(ic) else 0.0
    except:
        return 0.0


def calculate_confusion_matrix(
    y_true: pd.Series, y_pred: pd.Series, threshold: float = 0.0
) -> dict:
    """Calculate confusion matrix for 3-class classification.

    The model predicts 3 classes: 0=Down, 1=Neutral, 2=Up.

    Args:
        y_true: True class labels (0, 1, 2)
        y_pred: Predicted class labels (0, 1, 2)
        threshold: Unused, kept for backward compatibility

    Returns:
        Dict with 3x3 confusion matrix, overall accuracy, weighted
        precision/recall/F1, and per-class precision/recall/F1
    """
    if threshold != 0.0:
        logger.warning("threshold is ignored for 3-class confusion matrix")

    y_true = y_true.dropna()
    y_pred = y_pred.loc[y_true.index]

    nan_metrics = {
        "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "accuracy": float("nan"),
        "precision_weighted": float("nan"),
        "recall_weighted": float("nan"),
        "f1_weighted": float("nan"),
        "precision_per_class": [float("nan")] * 3,
        "recall_per_class": [float("nan")] * 3,
        "f1_per_class": [float("nan")] * 3,
    }

    if len(y_true) == 0:
        return nan_metrics

    labels = [0, 1, 2]
    cm = sklearn_confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    cm_list = [[int(cell) for cell in row] for row in cm]

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_weighted = float(
        precision_score(
            y_true,
            y_pred,
            average="weighted",
            labels=labels,
            zero_division=0,
        )
    )
    recall_weighted = float(
        recall_score(
            y_true,
            y_pred,
            average="weighted",
            labels=labels,
            zero_division=0,
        )
    )
    f1_weighted = float(
        f1_score(
            y_true,
            y_pred,
            average="weighted",
            labels=labels,
            zero_division=0,
        )
    )

    precision_per_class = precision_score(
        y_true,
        y_pred,
        average=None,
        labels=labels,
        zero_division=0,
    )
    recall_per_class = recall_score(
        y_true,
        y_pred,
        average=None,
        labels=labels,
        zero_division=0,
    )
    f1_per_class = f1_score(
        y_true,
        y_pred,
        average=None,
        labels=labels,
        zero_division=0,
    )

    return {
        "confusion_matrix": cm_list,
        "accuracy": accuracy,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "precision_per_class": [float(x) for x in precision_per_class],
        "recall_per_class": [float(x) for x in recall_per_class],
        "f1_per_class": [float(x) for x in f1_per_class],
    }


def calculate_class_imbalance(
    y_true: pd.Series, threshold: float = 0.0
) -> dict:
    """Calculate class imbalance for bullish vs bearish events.

    Args:
        y_true: Actual returns (positive = bullish, negative = bearish)
        threshold: Threshold for classification (default 0.0)

    Returns:
        Dict with counts, percentages, and imbalance ratio
    """
    y_true = y_true.dropna()

    if len(y_true) == 0:
        return {
            "n_total": 0,
            "n_bullish": 0,
            "n_bearish": 0,
            "pct_bullish": float("nan"),
            "pct_bearish": float("nan"),
            "imbalance_ratio": float("nan"),
        }

    n_bullish = int((y_true > threshold).sum())
    n_bearish = int((y_true <= threshold).sum())
    n_total = len(y_true)

    pct_bullish = n_bullish / n_total * 100
    pct_bearish = n_bearish / n_total * 100

    # Imbalance ratio: majority class / minority class
    imbalance_ratio = (
        max(n_bullish, n_bearish) / min(n_bullish, n_bearish)
        if min(n_bullish, n_bearish) > 0
        else float("inf")
    )

    return {
        "n_total": n_total,
        "n_bullish": n_bullish,
        "n_bearish": n_bearish,
        "pct_bullish": float(pct_bullish),
        "pct_bearish": float(pct_bearish),
        "imbalance_ratio": float(imbalance_ratio),
    }


def calculate_max_drawdown(returns: pd.Series) -> float:
    """Calculate maximum drawdown from cumulative returns.

    Args:
        returns: Series of returns

    Returns:
        Maximum drawdown as a positive number (e.g., 0.15 = 15% drawdown)
    """
    if len(returns) == 0:
        return float("nan")

    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_dd = abs(drawdown.min())

    return float(max_dd) if not np.isnan(max_dd) else 0.0


def calculate_sortino_ratio(
    returns: pd.Series, events_per_year: float = None
) -> float:
    """Calculate Sortino ratio (return / downside deviation).

    Like Sharpe but only penalizes downside volatility.

    Args:
        returns: Series of returns
        events_per_year: Number of events per year for annualization

    Returns:
        Sortino ratio
    """
    if len(returns) == 0:
        return float("nan")

    mean_return = returns.mean()
    downside_returns = returns[
        returns < mean_return
    ]  # Use mean as threshold instead of 0

    if len(downside_returns) == 0:
        return 0.0  # No downside volatility, return 0 instead of inf

    downside_std = downside_returns.std()

    if downside_std == 0 or np.isnan(downside_std):
        return 0.0

    sortino = mean_return / downside_std

    # Annualize if events_per_year provided
    if events_per_year is not None and events_per_year > 0:
        sortino = sortino * np.sqrt(events_per_year)

    return float(sortino)


def calculate_win_rate(returns: pd.Series) -> float:
    """Calculate win rate (% of profitable trades).

    Args:
        returns: Series of returns

    Returns:
        Win rate as decimal (0.0 to 1.0)
    """
    if len(returns) == 0:
        return float("nan")

    wins = (returns > 0).sum()
    total = len(returns)

    return float(wins / total) if total > 0 else 0.0


def calculate_profit_factor(returns: pd.Series) -> float:
    """Calculate profit factor (gross profit / gross loss).

    Args:
        returns: Series of returns

    Returns:
        Profit factor (>1 is profitable)
    """
    if len(returns) == 0:
        return float("nan")

    gross_profit = returns[returns > 0].sum()
    gross_loss = abs(returns[returns < 0].sum())

    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 1.0

    return float(gross_profit / gross_loss)


def calculate_avg_win_loss(returns: pd.Series) -> tuple[float, float]:
    """Calculate average win and average loss.

    Args:
        returns: Series of returns

    Returns:
        Tuple of (avg_win, avg_loss) where avg_loss is negative
    """
    if len(returns) == 0:
        return (0.0, 0.0)

    wins = returns[returns > 0]
    losses = returns[returns < 0]

    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0

    return (avg_win, avg_loss)


def summarize_returns(
    r: pd.Series,
    events_per_year: float = None,
    trading_dates: pd.Series = None,
    actual_returns: pd.Series = None,
) -> dict[str, float]:
    """Summarize return series with comprehensive trading metrics.

    Args:
        r: Series of strategy returns (one per event/trade)
        events_per_year: Average number of events per year for annualization.
                        If None, will not compute annualized Sharpe.
        trading_dates: Trading dates for baseline calculation
        actual_returns: Actual market returns for baseline calculation

    Returns:
        Dict with trading and statistical metrics
    """
    r = r.dropna().astype(float)
    if len(r) == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "vol": float("nan"),
            "sharpe": float("nan"),
            "sharpe_annual": float("nan"),
            "sortino": float("nan"),
            "max_drawdown": float("nan"),
            "calmar": float("nan"),
            "win_rate": float("nan"),
            "profit_factor": float("nan"),
            "avg_win": float("nan"),
            "avg_loss": float("nan"),
            "hit_rate": float("nan"),
        }

    mean = float(r.mean())
    vol = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(mean / vol) if vol > 0 else float("nan")

    # Annualized Sharpe: scale by sqrt of events per year
    if events_per_year is None or events_per_year <= 0:
        raise ValueError(
            "events_per_year must be provided and positive for "
            "Sharpe annualization"
        )
    sharpe_annual = sharpe * np.sqrt(events_per_year)

    # Calculate advanced metrics
    sortino = calculate_sortino_ratio(r, events_per_year)
    max_dd = calculate_max_drawdown(r)

    # Calmar: annualized return / max drawdown
    annualized_return = mean * (events_per_year if events_per_year else 250)
    calmar = annualized_return / max_dd if max_dd > 0 else float("nan")

    # Calculate baseline returns (always short strategy)
    baseline_returns = None
    if actual_returns is not None and len(actual_returns) == len(r):
        # Baseline: always go short (-1.0 position)
        baseline_returns = -actual_returns.reindex(r.index)
        logger.info(
            f"Calculated baseline returns: mean={baseline_returns.mean():.6f}"
        )

    win_rate = calculate_win_rate(r)

    profit_factor = calculate_profit_factor(r)
    avg_win, avg_loss = calculate_avg_win_loss(r)
    hit_rate = float((r > 0).mean())

    return {
        "n": int(len(r)),
        "mean": mean,
        "vol": vol,
        "sharpe": sharpe,
        "sharpe_annual": sharpe_annual,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "hit_rate": hit_rate,
    }


def calculate_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Calculate accuracy score for classification.

    Args:
        y_true: True class labels
        y_pred: Predicted class labels

    Returns:
        Accuracy score
    """
    return float(accuracy_score(y_true, y_pred))


def calculate_f1_score(
    y_true: pd.Series, y_pred: pd.Series, average: str = "weighted"
) -> float:
    """Calculate F1 score for classification.

    Args:
        y_true: True class labels
        y_pred: Predicted class labels
        average: Averaging method ('weighted', 'macro', 'micro')

    Returns:
        F1 score
    """
    return float(f1_score(y_true, y_pred, average=average))


def calculate_precision(
    y_true: pd.Series, y_pred: pd.Series, average: str = "weighted"
) -> float:
    """Calculate precision score for classification.

    Args:
        y_true: True class labels
        y_pred: Predicted class labels
        average: Averaging method ('weighted', 'macro', 'micro')

    Returns:
        Precision score
    """
    return float(precision_score(y_true, y_pred, average=average))


def calculate_recall(
    y_true: pd.Series, y_pred: pd.Series, average: str = "weighted"
) -> float:
    """Calculate recall score for classification.

    Args:
        y_true: True class labels
        y_pred: Predicted class labels
        average: Averaging method ('weighted', 'macro', 'micro')

    Returns:
        Recall score
    """
    return float(recall_score(y_true, y_pred, average=average))


def classification_to_strategy_returns(
    y_true: pd.Series,
    y_pred: pd.Series,
    trading_dates: pd.Series = None,
    position_mapping: dict[int, float] = None,
) -> pd.Series:
    """Convert classification predictions into strategy returns.

    Args:
        y_true: Actual returns (for calculation)
        y_pred: Predicted class labels (0=Strong Down, 1=Neutral, 2=Strong Up)
        trading_dates: Trading dates for portfolio allocation
        position_mapping: Mapping from class to position size.
                          Default: {0: -1.0, 1: 0.0, 2: 1.0}

    Returns:
        Series of strategy returns
    """
    if position_mapping is None:
        position_mapping = {
            0: -1.0,
            1: 0.0,
            2: 1.0,
        }  # Strong Down=Short, Neutral=Flat, Strong Up=Long

    # Map predicted classes to positions
    positions = y_pred.map(position_mapping).fillna(0.0)

    # Apply portfolio allocation if trading_dates provided
    if trading_dates is not None:
        trades_per_day = trading_dates.map(trading_dates.value_counts())
        position_size = 1.0 / trades_per_day.to_numpy()
        pos = positions * position_size
    else:
        pos = positions

    # Strategy returns = position × actual returns
    strategy_returns = pos * y_true

    return strategy_returns
