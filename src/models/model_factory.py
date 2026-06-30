"""Multi-model comparison framework for classification tasks.

Trains and evaluates multiple model architectures side-by-side to identify
the best approach for direction classification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
import optuna

from src.models.performance_metrics import calculate_accuracy, calculate_f1_score

import warnings
from sklearn.exceptions import DataConversionWarning

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Try to import PyTorch for GRU
try:
    import torch
    import torch.nn as nn

    HAS_PYTORCH = True
except ImportError:
    HAS_PYTORCH = False

# Try to import XGBoost (optional dependency)
try:
    import xgboost as xgb

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

logger = logging.getLogger(__name__)


# GRU implementation removed for classification
# To be re-implemented for multi-class classification if needed.


@dataclass
class OptunaConfig:
    """Configuration for Optuna hyperparameter tuning."""

    n_trials: int = 30
    timeout: int | None = None  # seconds per model
    n_jobs: int = 1  # parallel trials
    show_progress_bar: bool = False
    seed: int = 42

    # Pruning settings
    enable_pruning: bool = True
    n_startup_trials: int = 5
    n_warmup_steps: int = 3

    # Model-specific trial counts (override n_trials for specific models)
    model_trials: dict[str, int] | None = None

    def get_trials_for_model(self, model_name: str) -> int:
        """Get number of trials for a specific model."""
        if self.model_trials and model_name in self.model_trials:
            return self.model_trials[model_name]
        return self.n_trials


@dataclass
class ModelConfig:
    """Configuration for a single model."""

    name: str
    model: Any
    use_sample_weights: bool = True
    use_scaling: bool = True
    calibrate: bool = False  # Apply isotonic calibration


class TwoStageModel:
    """Two-stage model: binary classifier for direction + regressor for magnitude.

    Stage 1: Predict direction (up/down) with balanced classification
    Stage 2: Predict magnitude conditional on predicted direction
    """

    def __init__(
        self,
        classifier=None,
        regressor_up=None,
        regressor_down=None,
        random_state=0,
    ):
        self.classifier = classifier or DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=random_state,
        )
        self.regressor_up = regressor_up or DecisionTreeRegressor(
            max_depth=4, min_samples_leaf=10, random_state=random_state
        )
        self.regressor_down = regressor_down or DecisionTreeRegressor(
            max_depth=4, min_samples_leaf=10, random_state=random_state
        )
        self.scaler = StandardScaler()

    def fit(self, X, y, sample_weight=None):
        """Fit the two-stage model."""
        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Stage 1: Train binary classifier for direction
        y_direction = (y > 0).astype(int)
        self.classifier.fit(X_scaled, y_direction, sample_weight=sample_weight)

        # Stage 2: Train separate regressors for up/down
        # Predict direction on training data
        y_pred_direction = self.classifier.predict(X_scaled)

        # Train regressor for predicted "up" cases
        mask_up = y_pred_direction == 1
        if mask_up.sum() > 10:  # Need minimum samples
            X_up = X_scaled[mask_up]
            y_up = y.iloc[mask_up] if isinstance(y, pd.Series) else y[mask_up]
            weights_up = sample_weight[mask_up] if sample_weight is not None else None
            self.regressor_up.fit(X_up, y_up, sample_weight=weights_up)

        # Train regressor for predicted "down" cases
        mask_down = y_pred_direction == 0
        if mask_down.sum() > 10:
            X_down = X_scaled[mask_down]
            y_down = y.iloc[mask_down] if isinstance(y, pd.Series) else y[mask_down]
            weights_down = (
                sample_weight[mask_down] if sample_weight is not None else None
            )
            self.regressor_down.fit(X_down, y_down, sample_weight=weights_down)

        return self

    def predict(self, X):
        """Predict using two-stage approach."""
        X_scaled = self.scaler.transform(X)

        # Stage 1: Predict direction
        y_pred_direction = self.classifier.predict(X_scaled)

        # Stage 2: Predict magnitude based on direction
        predictions = np.zeros(len(X))

        mask_up = y_pred_direction == 1
        if mask_up.sum() > 0:
            predictions[mask_up] = self.regressor_up.predict(X_scaled[mask_up])

        mask_down = y_pred_direction == 0
        if mask_down.sum() > 0:
            predictions[mask_down] = self.regressor_down.predict(X_scaled[mask_down])

        return predictions


class EnsembleModel:
    """Ensemble of multiple models with weighted averaging.

    Combines predictions from multiple models using weights based on
    validation performance (e.g., Sharpe ratio).
    """

    def __init__(self, models: list[tuple[Any, float]]):
        """
        Args:
            models: List of (model, weight) tuples
        """
        self.models = models
        # Normalize weights
        total_weight = sum(w for _, w in models)
        self.models = [(m, w / total_weight) for m, w in models]

    def predict(self, X):
        """Predict using weighted average of all models and return discrete classes."""
        predictions = np.zeros(len(X))

        for model, weight in self.models:
            pred = model.predict(X)

            # Handle 2D predictions (flatten to 1D)
            if hasattr(pred, "flatten"):
                pred = pred.flatten()
            elif hasattr(pred, "ravel"):
                pred = pred.ravel()

            predictions += weight * pred

        # Convert weighted averages to discrete class labels (0, 1, 2)
        # Clip to valid range and round to nearest integer
        predictions = np.clip(predictions, 0, 2)
        predictions = np.round(predictions).astype(int)

        return predictions


def optimize_threshold(
    y_true: pd.Series,
    y_pred: np.ndarray | pd.Series,
    trading_dates: pd.Series,
    events_per_year: float,
) -> tuple[float, float]:
    """Find threshold that maximizes Sharpe ratio for classification.

    Args:
        y_true: Actual returns (for strategy calculation)
        y_pred: Predicted class probabilities or classes
        trading_dates: Trading dates for position sizing
        events_per_year: Event frequency for annualization

    Returns:
        Tuple of (optimal_threshold, best_sharpe)
    """
    from src.models.performance_metrics import (
        classification_to_strategy_returns,
        summarize_returns,
    )

    # For classification, we need to test different position mappings
    # Since we have 3 classes, we test different thresholds for class 2 (Strong Up)
    thresholds = np.array([0, 1])  # Only meaningful thresholds for 3-class

    best_threshold = 0.0
    best_sharpe = -np.inf

    for thresh in thresholds:
        # Create position mapping based on threshold
        if thresh == 0:
            # Conservative: only take Strong Up positions
            position_mapping = {0: -1.0, 1: 0.0, 2: 1.0}
        else:
            # Aggressive: take both Neutral and Strong Up as long
            position_mapping = {0: -1.0, 1: 1.0, 2: 1.0}

        strat = classification_to_strategy_returns(
            y_true=y_true,
            y_pred=pd.Series(y_pred, index=y_true.index),
            trading_dates=trading_dates,
            position_mapping=position_mapping,
        )
        metrics = summarize_returns(strat, events_per_year=events_per_year)
        sharpe = metrics["sharpe"]

        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_threshold = thresh

    logger.info(
        f"  Optimal threshold: {best_threshold:.4f} (Sharpe: {best_sharpe:.4f} vs 0.0 threshold)"
    )
    return best_threshold, best_sharpe


def optimize_hist_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sample_weights: np.ndarray | None = None,
    n_trials: int = 50,
) -> dict:
    """Optimize HistGradientBoosting hyperparameters using Optuna.

    Args:
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        sample_weights: Optional sample weights for training
        n_trials: Number of Optuna trials

    Returns:
        Best hyperparameters
    """
    import os

    # Prevent OpenMP threading conflicts that cause segfaults
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    logger.info("  Optimizing HistGradientBoosting hyperparameters...")

    def objective(trial: optuna.Trial) -> float:
        """Optuna objective function."""
        # NOTE: early_stopping disabled during Optuna tuning to prevent segfaults
        # The validation set is already separate, so we use fixed iterations
        params = {
            "max_iter": trial.suggest_int("max_iter", 100, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.1, 10.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 50),
            "max_bins": 128,  # Reduce memory usage
            "early_stopping": False,  # Disabled to prevent segfaults during Optuna
            "random_state": 0,
        }

        model = HistGradientBoostingClassifier(**params)

        try:
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_train)
            X_va_scaled = scaler.transform(X_val)

            model.fit(X_tr_scaled, y_train, sample_weight=sample_weights)
            y_pred = model.predict(X_va_scaled)
            accuracy = calculate_accuracy(y_val, pd.Series(y_pred, index=y_val.index))

            return accuracy if np.isfinite(accuracy) else -np.inf
        except Exception as e:
            logger.warning(f"Trial failed: {e}")
            return -np.inf

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    logger.info(f"  Best Accuracy: {study.best_value:.4f}")
    logger.info(f"  Best params: {study.best_params}")

    return study.best_params


def optimize_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sample_weights: np.ndarray | None = None,
    n_trials: int = 50,
) -> dict:
    """Optimize GradientBoosting hyperparameters using Optuna."""
    logger.info("  Optimizing GradientBoosting hyperparameters...")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
            "min_samples_split": trial.suggest_int("min_samples_split", 10, 100),
            "random_state": 0,
        }

        model = GradientBoostingClassifier(**params)

        try:
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_train)
            X_va_scaled = scaler.transform(X_val)

            model.fit(X_tr_scaled, y_train, sample_weight=sample_weights)
            y_pred = model.predict(X_va_scaled)
            accuracy = calculate_accuracy(y_val, pd.Series(y_pred, index=y_val.index))

            return accuracy if np.isfinite(accuracy) else -np.inf
        except Exception as e:
            logger.warning(f"Trial failed: {e}")
            return -np.inf

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    logger.info(f"  Best Accuracy: {study.best_value:.4f}")
    logger.info(f"  Best params: {study.best_params}")

    return study.best_params


def optimize_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sample_weights: np.ndarray | None = None,
    n_trials: int = 50,
) -> dict:
    """Optimize XGBoost hyperparameters using Optuna."""
    if not HAS_XGBOOST:
        return {}

    import os

    # Prevent OpenMP threading conflicts that cause segfaults
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    logger.info("  Optimizing XGBoost hyperparameters...")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0),
            "random_state": 0,
            "n_jobs": 1,  # Single-threaded to prevent segfaults
            "verbosity": 0,
        }

        model = xgb.XGBClassifier(**params)

        try:
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_train)
            X_va_scaled = scaler.transform(X_val)

            model.fit(X_tr_scaled, y_train, sample_weight=sample_weights)
            y_pred = model.predict(X_va_scaled)
            accuracy = calculate_accuracy(y_val, pd.Series(y_pred, index=y_val.index))

            return accuracy if np.isfinite(accuracy) else -np.inf
        except Exception as e:
            logger.warning(f"Trial failed: {e}")
            return -np.inf

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    logger.info(f"  Best Accuracy: {study.best_value:.4f}")
    logger.info(f"  Best params: {study.best_params}")

    return study.best_params


def optimize_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sample_weights: np.ndarray | None = None,
    n_trials: int = 50,
) -> dict:
    """Optimize RandomForest hyperparameters using Optuna."""
    logger.info("  Optimizing RandomForest hyperparameters...")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 5, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", None]
            ),
            "random_state": 0,
            "n_jobs": 1,  # Single-threaded during Optuna to prevent segfaults
        }

        model = RandomForestClassifier(**params)

        try:
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_train)
            X_va_scaled = scaler.transform(X_val)

            model.fit(X_tr_scaled, y_train, sample_weight=sample_weights)
            y_pred = model.predict(X_va_scaled)
            accuracy = calculate_accuracy(y_val, pd.Series(y_pred, index=y_val.index))

            return accuracy if np.isfinite(accuracy) else -np.inf
        except Exception as e:
            logger.warning(f"Trial failed: {e}")
            return -np.inf

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    logger.info(f"  Best Accuracy: {study.best_value:.4f}")
    logger.info(f"  Best params: {study.best_params}")

    return study.best_params


def create_model_from_params(model_name: str, params: dict) -> Any:
    """Create a model instance from name and hyperparameters.

    Args:
        model_name: Name of the model
        params: Hyperparameters dictionary

    Returns:
        Instantiated model
    """
    model_map = {
        "GradientBoosting": GradientBoostingRegressor,
        "HistGradientBoosting": HistGradientBoostingRegressor,
        "RandomForest": RandomForestRegressor,
        "ExtraTrees": ExtraTreesRegressor,
    }

    # Add optional dependencies if available
    if HAS_XGBOOST:
        model_map["XGBoost"] = xgb.XGBRegressor

    if model_name not in model_map:
        raise ValueError(f"Unknown model: {model_name}")

    return model_map[model_name](**params)


def optimize_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sample_weights: np.ndarray | None = None,
    optuna_config: OptunaConfig | None = None,
) -> dict | None:
    """Centralized function to optimize any model's hyperparameters.

    Args:
        model_name: Name of the model to optimize
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        sample_weights: Optional sample weights
        optuna_config: Optuna configuration (uses defaults if None)

    Returns:
        Best hyperparameters dict, or None if model doesn't support tuning
    """
    if optuna_config is None:
        optuna_config = OptunaConfig()

    n_trials = optuna_config.get_trials_for_model(model_name)

    # Map model names to their optimization functions
    optimizer_map = {
        "GradientBoosting": optimize_gradient_boosting,
        "HistGradientBoosting": optimize_hist_gradient_boosting,
        "XGBoost": optimize_xgboost,
        "RandomForest": optimize_random_forest,
    }

    if model_name not in optimizer_map:
        logger.debug(f"  No Optuna tuning available for {model_name}")
        return None

    optimizer_func = optimizer_map[model_name]

    try:
        logger.info(f"\nTuning {model_name}...")
        tuned_params = optimizer_func(
            X_train,
            y_train,
            X_val,
            y_val,
            sample_weights=sample_weights,
            n_trials=n_trials,
        )
        logger.info(f"  ✓ {model_name} tuned successfully")
        return tuned_params
    except Exception as e:
        logger.warning(f"  ✗ {model_name} tuning failed: {e}")
        return None


def get_model_configs() -> list[ModelConfig]:
    """Get configurations for all models to compare.

    Returns:
        List of ModelConfig objects for different model architectures
    """
    configs = [
        # 1. Logistic Regression (baseline - interpretable)
        ModelConfig(
            name="LogisticRegression",
            model=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=1.0,
                            penalty="l2",
                            solver="lbfgs",
                            max_iter=1000,
                            random_state=0,
                        ),
                    ),
                ]
            ),
            use_sample_weights=True,
            use_scaling=False,  # Already in pipeline
            calibrate=False,
        ),
        # 2. Gradient Boosting (captures non-linear patterns)
        ModelConfig(
            name="GradientBoosting",
            model=GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                min_samples_leaf=10,
                random_state=0,
            ),
            use_sample_weights=True,
            use_scaling=True,
            calibrate=False,
        ),
        # 3. HistGradientBoosting (faster, handles missing values)
        ModelConfig(
            name="HistGradientBoosting",
            model=HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=5,
                learning_rate=0.05,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=0,
            ),
            use_sample_weights=True,
            use_scaling=True,
            calibrate=False,
        ),
        # 4. RandomForest (ensemble of decision trees)
        ModelConfig(
            name="RandomForest",
            model=RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=5,
                max_features="sqrt",
                random_state=0,
                n_jobs=-1,
            ),
            use_sample_weights=True,
            use_scaling=True,
            calibrate=False,
        ),
    ]

    # Add GRU if PyTorch is available
    """
    # Note: GRU model removed as it was configured for regression, not classification
    # TODO: Implement GRUClassifier if needed for future use
    """
    # Add XGBoost if available
    if HAS_XGBOOST:
        configs.append(
            ModelConfig(
                name="XGBoost",
                model=xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=0,
                    n_jobs=-1,
                ),
                use_sample_weights=True,
                use_scaling=True,
                calibrate=False,
            )
        )

    return configs


def train_single_model(
    config: ModelConfig,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
) -> tuple[Any, IsotonicRegression | None]:
    """Train a single model with optional calibration.

    Args:
        config: Model configuration
        X_train: Training features
        y_train: Training target
        X_val: Validation features (for calibration)
        y_val: Validation target (for calibration)

    Returns:
        Tuple of (trained_model, calibrator)
    """
    logger.info(f"\nTraining {config.name}...")

    # Prepare data
    X_tr = X_train.copy()
    y_tr = y_train.copy()

    # Apply scaling if needed
    scaler = None
    if config.use_scaling:
        scaler = StandardScaler()
        X_tr = pd.DataFrame(
            scaler.fit_transform(X_tr), columns=X_tr.columns, index=X_tr.index
        )

    # Compute sample weights if needed
    sample_weights = None
    if config.use_sample_weights:
        sample_weights = compute_sample_weight("balanced", y_tr)
        class_counts = pd.Series(y_tr).value_counts().sort_index()
        logger.info(
            f"  Sample weights - Class 0: {sample_weights[y_tr == 0].mean():.3f}, "
            f"Class 1: {sample_weights[y_tr == 1].mean():.3f}, "
            f"Class 2: {sample_weights[y_tr == 2].mean():.3f}"
        )

    # Train model
    try:
        if config.use_sample_weights and sample_weights is not None:
            # Check if model supports sample_weight
            if hasattr(config.model, "fit"):
                # Try to fit with sample_weight
                try:
                    if isinstance(config.model, Pipeline):
                        # For pipelines, pass to final estimator
                        # Get the name of the last step in the pipeline
                        final_step_name = list(config.model.named_steps.keys())[-1]
                        fit_params = {
                            f"{final_step_name}__sample_weight": sample_weights
                        }
                        config.model.fit(X_tr, y_tr, **fit_params)
                    else:
                        config.model.fit(X_tr, y_tr, sample_weight=sample_weights)
                except TypeError:
                    # Model doesn't support sample_weight
                    logger.warning(
                        f"  {config.name} doesn't support sample_weight, training without it"
                    )
                    config.model.fit(X_tr, y_tr)
        else:
            config.model.fit(X_tr, y_tr)

        logger.info(f"  ✓ {config.name} trained successfully")

    except Exception as e:
        logger.error(f"  ✗ {config.name} training failed: {e}")
        raise

    # Apply isotonic calibration if requested
    calibrator = None
    if config.calibrate and X_val is not None and y_val is not None:
        logger.info(f"  Applying isotonic calibration to {config.name}...")

        # Get validation predictions
        X_val_scaled = X_val.copy()
        if config.use_scaling and scaler is not None:
            X_val_scaled = pd.DataFrame(
                scaler.transform(X_val_scaled),
                columns=X_val_scaled.columns,
                index=X_val_scaled.index,
            )

        y_pred_val = config.model.predict(X_val_scaled)

        # Fit calibrator
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(y_pred_val, y_val)
        logger.info(f"  ✓ Calibration fitted")

    # Store scaler in model for later use
    if config.use_scaling and scaler is not None:
        config.model._scaler = scaler

    return config.model, calibrator


def predict_with_model(
    model: Any,
    X: pd.DataFrame,
    calibrator: IsotonicRegression | None = None,
    return_probabilities: bool = False,
) -> np.ndarray | pd.DataFrame:
    """Make predictions with optional calibration.

    Args:
        model: Trained model
        X: Features to predict on
        calibrator: Optional isotonic calibrator
        return_probabilities: If True, return class probabilities

    Returns:
        Predictions array or DataFrame of probabilities
    """
    # Apply scaling if model has stored scaler
    X_pred = X.copy()
    if hasattr(model, "_scaler"):
        X_pred = pd.DataFrame(
            model._scaler.transform(X_pred),
            columns=X_pred.columns,
            index=X_pred.index,
        )

    # Get predictions or probabilities
    if return_probabilities and hasattr(model, "predict_proba"):
        # Get class probabilities
        y_pred = model.predict_proba(X_pred)

        # Convert to DataFrame with proper column names
        if hasattr(y_pred, "toarray"):
            # Handle sparse matrices
            y_pred = y_pred.toarray()

        prob_df = pd.DataFrame(
            y_pred, index=X_pred.index, columns=[0, 1, 2]  # Classes: Down, Neutral, Up
        )

        # Apply calibration if available (for probabilities)
        if calibrator is not None:
            # Calibrate each class probability separately
            for col in prob_df.columns:
                prob_df[col] = calibrator.transform(prob_df[col])

        return prob_df
    else:
        # Get class predictions
        y_pred = model.predict(X_pred)

        # Handle CatBoost 2D predictions (flatten to 1D)
        if hasattr(y_pred, "flatten"):
            y_pred = y_pred.flatten()
        elif hasattr(y_pred, "ravel"):
            y_pred = y_pred.ravel()

        # Apply calibration if available
        if calibrator is not None:
            y_pred = calibrator.transform(y_pred)

        return y_pred
