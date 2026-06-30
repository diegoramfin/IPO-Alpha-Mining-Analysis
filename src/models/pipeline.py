"""Production ML pipeline for multi-model training and evaluation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier,
                              HistGradientBoostingClassifier)
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from tabulate import tabulate

from src.analysis.visualization import plot_single_model_predictions
from src.models.feature_engineering import FeaturePCAReducer, PCAConfig
from src.models.model_factory import (EnsembleModel, ModelConfig, OptunaConfig,
                                      get_model_configs, optimize_model,
                                      optimize_threshold, predict_with_model,
                                      train_single_model)
from src.models.performance_metrics import (calculate_accuracy,
                                            calculate_confusion_matrix,
                                            calculate_f1_score,
                                            calculate_precision,
                                            calculate_recall,
                                            classification_to_strategy_returns,
                                            summarize_returns)
from src.models.portfolio_management import (
    PaleologoConfig, PaleologoPositionSizer,
    calculate_strategy_returns_with_paleologo, create_paleologo_config)
from src.utils.run_manager import RunContext, get_project_root

logger = logging.getLogger(__name__)


def _model_features(df: pd.DataFrame) -> list[str]:
    """Get list of feature columns for model training.

    Args:
        df: DataFrame with all features

    Returns:
        List of feature column names
    """
    # Exclude target and metadata columns
    exclude_cols = {
        "target_class",
        "r_OC",
        "r_CO",
        "r_CC",
        "trading_date",
        "symbol",
        "timestamp",
        "close_prev",
        "open",
        "close",
        "high",
        "low",
        "volume",
    }

    # Get all numeric columns except exclusions
    feature_cols = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col not in exclude_cols and not col.startswith("Unnamed:"):
            feature_cols.append(col)

    return sorted(feature_cols)


def _walk_forward_splits(df: pd.DataFrame) -> list[dict]:
    """Generate walk-forward validation splits.

    Args:
        df: DataFrame with date column

    Returns:
        List of split dictionaries with train/val/test DataFrames
    """
    splits = []

    # Sort by date
    df = df.sort_values("trading_date")

    # Define walk-forward periods (2 splits; the final fold is held out
    # and returned by _hold_out_split() for final evaluation only).
    # Split 1: 2023H1 train, 2023H2 val, 2024H1 test
    # Split 2: 2023H2 train, 2024H1 val, 2024H2 test
    # A 7-day calendar purge gap (~5 trading days) is inserted between
    # train/val and val/test to prevent temporal leakage.

    # Convert dates to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(df["trading_date"]):
        df["trading_date"] = pd.to_datetime(df["trading_date"])

    # Define split points (7-day purge gaps between periods)
    split_dates = [
        # Split 1: train 2023H1, purge, val 2023H2, purge, test 2024H1
        (
            "2023-01-01",
            "2023-06-30",
            "2023-07-07",
            "2023-12-31",
            "2024-01-07",
            "2024-06-30",
        ),
        # Split 2: train 2023H2, purge, val 2024H1, purge, test 2024H2
        (
            "2023-07-01",
            "2023-12-31",
            "2024-01-07",
            "2024-06-30",
            "2024-07-07",
            "2024-12-31",
        ),
    ]

    logger.info(
        "Walk-forward: 2 splits (with 7-day purge gaps). "
        "Final fold (2025H1) is locked as hold-out — "
        "use _hold_out_split() for final evaluation only."
    )

    for i, (
        train_start,
        train_end,
        val_start,
        val_end,
        test_start,
        test_end,
    ) in enumerate(split_dates):
        # Filter data for each period
        train_data = df[
            (df["trading_date"] >= train_start)
            & (df["trading_date"] <= train_end)
        ]
        val_data = df[
            (df["trading_date"] >= val_start) & (df["trading_date"] <= val_end)
        ]
        test_data = df[
            (df["trading_date"] >= test_start)
            & (df["trading_date"] <= test_end)
        ]

        # Skip if not enough data
        if len(train_data) < 50 or len(val_data) < 20 or len(test_data) < 20:
            continue

        splits.append(
            {
                "train": train_data,
                "val": val_data,
                "test": test_data,
                "name": f"WF{i+1}_{train_start[:4]}H{train_start[5:6]}"
                f"-{val_end[:4]}H{val_end[5:6]}",
            }
        )

    return splits


def _hold_out_split(df: pd.DataFrame) -> dict | None:
    """Return the locked hold-out split for final evaluation only.

    Per operator decision 2026-06-29, the final walk-forward fold is the
    held-out evaluation slice. It must NOT be used during model
    development or hyperparameter tuning.

    train: 2024-01-01 to 2024-06-30
    val:   2024-07-07 to 2024-12-31 (7-day purge after train)
    test:  2025-01-07 to 2025-06-30 (7-day purge after val)

    Args:
        df: DataFrame with date column

    Returns:
        Split dictionary with train/val/test DataFrames, or None if any
        period has insufficient data.
    """
    if not pd.api.types.is_datetime64_any_dtype(df["trading_date"]):
        df["trading_date"] = pd.to_datetime(df["trading_date"])

    train_data = df[
        (df["trading_date"] >= "2024-01-01")
        & (df["trading_date"] <= "2024-06-30")
    ]
    val_data = df[
        (df["trading_date"] >= "2024-07-07")
        & (df["trading_date"] <= "2024-12-31")
    ]
    test_data = df[
        (df["trading_date"] >= "2025-01-07")
        & (df["trading_date"] <= "2025-06-30")
    ]

    if len(train_data) < 50 or len(val_data) < 20 or len(test_data) < 20:
        return None

    return {
        "train": train_data,
        "val": val_data,
        "test": test_data,
        "name": "HOLDOUT_2024H1-2025H1",
    }


def train_models_walk_forward(
    df: pd.DataFrame,
    pca_config: PCAConfig | None = None,
    model_names: list[str] | None = None,
    optimize_thresholds: bool = True,
    optuna_config: OptunaConfig | None = None,
    include_ensemble: bool = True,
    save_plots: bool = False,
    plot_dir: Path | None = None,
    use_position_sizing: bool = True,
    position_config: PaleologoConfig | None = None,
) -> pd.DataFrame:
    """Compare multiple models using walk-forward validation.

    Args:
        df: Full dataset
        pca_config: Optional PCA configuration
        model_names: Optional list of model names to include (default: all)
        optimize_thresholds: If True, optimize decision threshold for each model
        optuna_config: Optional Optuna configuration for hyperparameter tuning
        include_ensemble: If True, add ensemble of top models
        save_plots: If True, save prediction plots (only after all splits complete)
        plot_dir: Directory to save plots
        use_position_sizing: If True, use Paleologo position sizing heuristics
        position_config: Optional position sizing configuration

    Returns:
        DataFrame with results for all models across all splits
    """

    # Get model configurations
    all_configs = get_model_configs()

    # Filter by requested models
    if model_names is not None:
        configs = [c for c in all_configs if c.name in model_names]
    else:
        configs = all_configs

    logger.info(f"\n{'='*80}")
    logger.info(f"MULTI-MODEL COMPARISON: {len(configs)} models")
    logger.info(f"{'='*80}")
    for config in configs:
        logger.info(f"  - {config.name}")
    logger.info(f"{'='*80}\n")

    # Calculate event frequency
    date_range = pd.to_datetime(df["trading_date"])
    years_span = (date_range.max() - date_range.min()).days / 365.25
    events_per_year = len(df) / years_span if years_span > 0 else 250

    # Get walk-forward splits
    splits = _walk_forward_splits(df)
    all_results = []

    # Initialize position sizer if enabled
    position_sizer = None
    if use_position_sizing:
        if position_config is None:
            position_config = create_paleologo_config(
                sizing_method="risk_parity",  # Paleologo's preferred method
                max_position_size=0.3,
                target_leverage=1.0,
                min_confidence=0.55,
            )
        position_sizer = PaleologoPositionSizer(position_config)
        logger.info(
            f"Paleologo position sizing enabled: method={position_config.sizing_method}, "
            f"max_pos={position_config.max_position_size:.2f}, "
            f"min_conf={position_config.min_confidence_threshold:.2f}"
        )

    # Store prediction data for plotting at the end
    plot_data = []

    for split_info in splits:
        logger.info(f"\n{'='*80}")
        logger.info(f"SPLIT: {split_info['name']}")
        logger.info(f"{'='*80}")

        train = split_info["train"]
        val = split_info["val"]
        test = split_info["test"]

        # Get features
        feats = _model_features(df)

        # Prepare data
        for part in [train, val, test]:
            part[feats] = part[feats].astype(float)
            part[feats] = part[feats].replace([np.inf, -np.inf], np.nan)
            part[feats] = part[feats].fillna(0.0)

        X_tr, y_tr = train[feats], train["target_class"].astype(int)
        X_va, y_va = val[feats], val["target_class"].astype(int)
        X_te, y_te = test[feats], test["target_class"].astype(int)

        # Apply PCA if configured
        if pca_config is not None:
            logger.info(f"Applying PCA...")
            pca_reducer = FeaturePCAReducer(pca_config)
            X_tr = pca_reducer.fit_transform(X_tr, feats)
            X_va = pca_reducer.transform(X_va, feats)
            X_te = pca_reducer.transform(X_te, feats)
            logger.info(
                f"Features after PCA: {X_tr.shape[1]} (from {len(feats)})"
            )

        # Hyperparameter tuning with Optuna
        if optuna_config is not None:
            logger.info("\n=== Hyperparameter Tuning with Optuna ===")

            # Compute sample weights for tuning (classification)
            sample_weights = compute_sample_weight(
                class_weight="balanced", y=y_tr
            )

            # Tune each model using centralized function
            for config in configs:
                tuned_params = optimize_model(
                    config.name,
                    X_tr,
                    y_tr,
                    X_va,
                    y_va,
                    sample_weights=sample_weights,
                    optuna_config=optuna_config,
                )

                if tuned_params is not None:
                    # Update model with tuned params
                    if config.name == "XGBoost":
                        import xgboost as xgb

                        config.model = xgb.XGBClassifier(**tuned_params)
                    elif config.name == "GradientBoosting":
                        config.model = GradientBoostingClassifier(
                            **tuned_params
                        )
                    elif config.name == "HistGradientBoosting":
                        config.model = HistGradientBoostingClassifier(
                            **tuned_params
                        )
                    elif config.name == "RandomForest":
                        from sklearn.ensemble import RandomForestClassifier

                        config.model = RandomForestClassifier(**tuned_params)
                    else:
                        logger.warning(
                            f"No tuning implementation for {config.name}"
                        )

        # Store trained models for ensemble
        trained_models = {}
        model_val_sharpes = {}

        # Train and evaluate each model
        for config in configs:
            try:
                # Train model
                model, calibrator = train_single_model(
                    config, X_tr, y_tr, X_va, y_va
                )

                # Store for ensemble
                trained_models[config.name] = (model, calibrator)

                # Evaluate on validation and test sets
                for split_name, X_data, y_data, df_split in [
                    ("val", X_va, y_va, val),
                    ("test", X_te, y_te, test),
                ]:
                    # Get predictions and probabilities
                    y_pred = predict_with_model(model, X_data, calibrator)
                    y_pred_series = pd.Series(y_pred, index=y_data.index)

                    # Get probabilities for position sizing
                    probabilities = predict_with_model(
                        model, X_data, calibrator, return_probabilities=True
                    )
                    if isinstance(probabilities, pd.DataFrame):
                        prob_df = probabilities
                    else:
                        # Fallback: create uniform probabilities
                        prob_df = pd.DataFrame(
                            [[0.33, 0.34, 0.33]] * len(y_data),
                            index=y_data.index,
                            columns=[0, 1, 2],
                        )

                    # Optimize threshold if requested
                    threshold = 0.0
                    if optimize_thresholds and split_name == "val":
                        threshold, opt_sharpe = optimize_threshold(
                            y_data,
                            y_pred,
                            df_split["trading_date"],
                            events_per_year,
                        )

                    # Calculate strategy returns
                    trading_dates = df_split["trading_date"]
                    actual_returns = df_split["r_OC"]

                    # Use position sizing if enabled, otherwise use legacy method
                    if use_position_sizing and position_sizer is not None:
                        strat = calculate_strategy_returns_with_paleologo(
                            y_true=actual_returns,
                            predictions=y_pred_series,
                            probabilities=prob_df,
                            trading_dates=trading_dates,
                            config=position_config,
                        )
                        sizing_method = (
                            f"Paleologo-{position_config.sizing_method}"
                        )
                    else:
                        # Legacy position mapping
                        if threshold == 0:
                            position_mapping = {
                                0: -1.0,
                                1: 0.0,
                                2: 1.0,
                            }  # Conservative
                        else:
                            position_mapping = {
                                0: -1.0,
                                1: 1.0,
                                2: 1.0,
                            }  # Aggressive

                        strat = classification_to_strategy_returns(
                            y_true=actual_returns,
                            y_pred=y_pred_series,
                            trading_dates=trading_dates,
                            position_mapping=position_mapping,
                        )
                        sizing_method = "EqualWeight"

                    # Summarize performance
                    metrics = summarize_returns(
                        strat,
                        events_per_year=events_per_year,
                        trading_dates=trading_dates,
                        actual_returns=actual_returns,  # Pass actual returns for baseline
                    )
                    metrics["split"] = split_name
                    metrics["model"] = config.name
                    metrics["wf_split"] = split_info["name"]
                    metrics["threshold"] = threshold
                    metrics["sizing_method"] = sizing_method

                    # Store validation Sharpe for ensemble weighting
                    if split_name == "val":
                        model_val_sharpes[config.name] = metrics["sharpe"]

                    # Add classification metrics
                    metrics["accuracy"] = calculate_accuracy(
                        y_data, y_pred_series
                    )
                    metrics["f1_score"] = calculate_f1_score(
                        y_data, y_pred_series
                    )
                    metrics["precision"] = calculate_precision(
                        y_data, y_pred_series
                    )
                    metrics["recall"] = calculate_recall(y_data, y_pred_series)

                    # Add confusion matrix
                    cm = calculate_confusion_matrix(y_data, y_pred_series)
                    metrics.update(cm)

                    all_results.append(metrics)

                    # Store data for plotting (only for test sets)
                    if (
                        save_plots
                        and split_name == "test"
                        and plot_dir is not None
                    ):
                        plot_data.append(
                            {
                                "model_name": config.name,
                                "y_true": y_data.values,
                                "y_pred": y_pred,
                                "split_name": split_info["name"],
                            }
                        )

                    # Log results
                    thresh_str = (
                        f"thresh={threshold:+.4f}"
                        if optimize_thresholds and split_name == "val"
                        else ""
                    )
                    logger.info(
                        f"  {config.name:25s} | {split_name:4s} | "
                        f"Sharpe: {metrics['sharpe']:+7.4f} | "
                        f"Accuracy: {metrics['accuracy']:+7.4f} | "
                        f"F1: {metrics['f1_score']:.3f} | "
                        f"{sizing_method} {thresh_str}"
                    )

            except Exception as e:
                logger.error(f"  ✗ {config.name} failed: {e}")
                logger.error(f"  ✗ Error type: {type(e).__name__}")
                logger.error(
                    f"  ✗ Shape info: X_tr={X_tr.shape if 'X_tr' in locals() else 'N/A'}, "
                    f"y_tr={y_tr.shape if 'y_tr' in locals() else 'N/A'}"
                )

                # Add debug info for specific models
                if config.name == "AdaBoost":
                    logger.error(
                        f"  ✗ AdaBoost debug - Checking data quality..."
                    )
                    if "y_tr" in locals():
                        logger.error(
                            f"  ✗ y_tr unique values: {np.unique(y_tr)}"
                        )
                        logger.error(
                            f"  ✗ y_tr value counts: {np.bincount(y_tr)}"
                        )
                    if "X_tr" in locals():
                        logger.error(
                            f"  ✗ X_tr contains NaN: {np.isnan(X_tr).any()}"
                        )
                        logger.error(
                            f"  ✗ X_tr contains inf: {np.isinf(X_tr).any()}"
                        )
                        logger.error(
                            f"  ✗ X_tr variance: {np.var(X_tr, axis=0).mean():.6f}"
                        )

                # Add failed result to maintain consistency
                failed_metrics = {
                    "split": split_name,
                    "model": config.name,
                    "wf_split": split_info["name"],
                    "sharpe": float("nan"),
                    "sharpe_annual": float("nan"),
                    "sortino": float("nan"),
                    "max_drawdown": float("nan"),
                    "calmar": float("nan"),
                    "omega": float("nan"),
                    "win_rate": float("nan"),
                    "profit_factor": float("nan"),
                    "mean": float("nan"),
                    "accuracy": float("nan"),
                    "f1_score": float("nan"),
                    "precision": float("nan"),
                    "recall": float("nan"),
                    "threshold": 0.0,
                    "sizing_method": "Failed",
                }
                all_results.append(failed_metrics)
                continue

        # Create ensemble of top 2 models if requested
        if include_ensemble and len(model_val_sharpes) >= 2:
            logger.info("\nCreating ensemble of top 2 models...")

            # Get top 2 models by validation Sharpe
            top_models = sorted(
                model_val_sharpes.items(), key=lambda x: x[1], reverse=True
            )[:2]
            top_model_names = [name for name, _ in top_models]
            logger.info(f"  Top models: {top_model_names}")

            # Create descriptive ensemble name
            ensemble_name = f"Ensemble_{'+'.join(top_model_names)}"

            # Create weighted ensemble
            ensemble_components = []
            for model_name, sharpe in top_models:
                model, calibrator = trained_models[model_name]
                ensemble_components.append((model, sharpe))

            ensemble = EnsembleModel(ensemble_components)

            # Evaluate ensemble
            for split_name, X_data, y_data, df_split in [
                ("val", X_va, y_va, val),
                ("test", X_te, y_te, test),
            ]:
                try:
                    y_pred = ensemble.predict(X_data)

                    # Handle 2D predictions (flatten to 1D)
                    if hasattr(y_pred, "flatten"):
                        y_pred = y_pred.flatten()
                    elif hasattr(y_pred, "ravel"):
                        y_pred = y_pred.ravel()

                    y_pred_series = pd.Series(y_pred, index=y_data.index)

                    # Optimize threshold for ensemble
                    threshold = 0.0
                    if optimize_thresholds and split_name == "val":
                        threshold, _ = optimize_threshold(
                            y_data,
                            y_pred,
                            df_split["trading_date"],
                            events_per_year,
                        )

                    trading_dates = df_split["trading_date"]
                    actual_returns = df_split["r_OC"]

                    # Create position mapping based on threshold
                    if threshold == 0:
                        position_mapping = {
                            0: -1.0,
                            1: 0.0,
                            2: 1.0,
                        }  # Conservative
                    else:
                        position_mapping = {
                            0: -1.0,
                            1: 1.0,
                            2: 1.0,
                        }  # Aggressive

                    strat = classification_to_strategy_returns(
                        y_true=actual_returns,
                        y_pred=y_pred_series,
                        trading_dates=trading_dates,
                        position_mapping=position_mapping,
                    )

                    metrics = summarize_returns(
                        strat,
                        events_per_year=events_per_year,
                        trading_dates=trading_dates,
                        actual_returns=actual_returns,  # Pass actual returns for baseline
                    )
                    metrics["split"] = split_name
                    metrics["model"] = ensemble_name
                    metrics["wf_split"] = split_info["name"]
                    metrics["threshold"] = threshold
                    # Add classification metrics for ensemble
                    metrics["accuracy"] = calculate_accuracy(
                        y_data, y_pred_series
                    )
                    metrics["f1_score"] = calculate_f1_score(
                        y_data, y_pred_series
                    )
                    metrics["precision"] = calculate_precision(
                        y_data, y_pred_series
                    )
                    metrics["recall"] = calculate_recall(y_data, y_pred_series)
                    cm = calculate_confusion_matrix(y_data, y_pred_series)
                    metrics.update(cm)

                    all_results.append(metrics)

                    # Store ensemble data for plotting (only for test sets)
                    if (
                        save_plots
                        and split_name == "test"
                        and plot_dir is not None
                    ):
                        plot_data.append(
                            {
                                "model_name": ensemble_name,
                                "y_true": y_data.values,
                                "y_pred": y_pred,
                                "split_name": split_info["name"],
                            }
                        )

                    thresh_str = (
                        f"thresh={threshold:+.4f}"
                        if optimize_thresholds and split_name == "val"
                        else ""
                    )
                    # Truncate ensemble name if too long for display
                    display_name = (
                        ensemble_name[:25]
                        if len(ensemble_name) <= 25
                        else ensemble_name[:22] + "..."
                    )
                    logger.info(
                        f"  {display_name:25s} | {split_name:4s} | "
                        f"Sharpe: {metrics['sharpe']:+7.4f} | "
                        f"Acc: {metrics['accuracy']:+7.4f} | "
                        f"F1: {metrics['f1_score']:.3f} {thresh_str}"
                    )
                except Exception as e:
                    logger.error(f"  ✗ Ensemble failed on {split_name}: {e}")

    results_df = pd.DataFrame(all_results)

    # Generate plots at the end (after all splits complete)
    if save_plots and plot_dir is not None and plot_data:
        logger.info(f"\nGenerating {len(plot_data)} prediction plots...")

        # Group data by model name to aggregate across splits
        model_plot_data = {}
        for data in plot_data:
            model_name = data["model_name"]
            if model_name not in model_plot_data:
                model_plot_data[model_name] = {
                    "y_true": [],
                    "y_pred": [],
                    "splits": [],
                }
            model_plot_data[model_name]["y_true"].append(data["y_true"])
            model_plot_data[model_name]["y_pred"].append(data["y_pred"])
            model_plot_data[model_name]["splits"].append(data["split_name"])

        # Generate one plot per model using all test data
        for model_name, data in model_plot_data.items():
            try:
                # Concatenate all test predictions across splits
                y_true_all = np.concatenate(data["y_true"])
                y_pred_all = np.concatenate(data["y_pred"])

                # Create plot filename
                safe_model_name = model_name.replace("/", "_").replace(
                    "+", "_"
                )
                plot_path = (
                    plot_dir / f"{safe_model_name}_predictions_vs_actuals.png"
                )

                # Generate plot
                plot_single_model_predictions(
                    y_true=y_true_all,
                    y_pred=y_pred_all,
                    model_name=model_name,
                    output_path=plot_path,
                )

                logger.info(
                    f"  ✅ Generated plot for {model_name} ({len(y_true_all)} total test samples)"
                )

            except Exception as e:
                logger.error(
                    f"  ✗ Failed to generate plot for {model_name}: {e}"
                )

        logger.info(f"Plot generation complete. Plots saved to: {plot_dir}")

    # Print summary
    logger.info(f"\n{'='*100}")
    logger.info("MULTI-MODEL COMPARISON SUMMARY")
    logger.info(f"{'='*100}")

    # Average across splits
    if results_df.empty:
        logger.warning("No successful model results to summarize")
        return None, None

    summary = (
        results_df.groupby(["model", "split"])
        .agg(
            {
                "sharpe": "mean",
                "sharpe_annual": "mean",
                "sortino": "mean",
                "max_drawdown": "mean",
                "calmar": "mean",
                "win_rate": "mean",
                "profit_factor": "mean",
                "accuracy": "mean",
                "f1_score": "mean",
                "precision": "mean",
                "recall": "mean",
                "mean": "mean",
            }
        )
        .round(4)
    )

    logger.info(
        "\nTest Set Performance (averaged across walk-forward splits):"
    )

    # Check if we have test results
    if "test" not in summary.index.get_level_values("split"):
        logger.warning(
            "No test results available - all models may have failed"
        )
        test_summary = pd.DataFrame()
    else:
        test_summary = summary.loc[(slice(None), "test"), :].droplevel("split")
        test_summary = test_summary.sort_values("sharpe", ascending=False)

    # Prepare data for tabulate
    table_data = []
    if test_summary.empty:
        logger.warning("No test performance data to display")
        table_data = [
            [
                "No successful model runs",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
            ]
        ]
    else:
        for model_name, row in test_summary.iterrows():
            table_data.append(
                [
                    model_name,
                    f"{row['sharpe']:+.4f}",
                    f"{row['sharpe_annual']:+.2f}",
                    f"{row['sortino']:+.4f}",
                    f"{row['accuracy']:+.3f}",
                    f"{row['f1_score']:+.3f}",
                    f"{row['precision']:+.3f}",
                    f"{row['recall']:+.3f}",
                    f"{row['win_rate']:.3f}",
                ]
            )

    # Create table with headers
    headers = [
        "Model",
        "Sharpe",
        "Annual",
        "Sortino",
        "Acc",
        "F1",
        "Prec",
        "Rec",
        "WinRate",
    ]
    table = tabulate(
        table_data,
        headers=headers,
        tablefmt="grid",
        stralign="left",
        numalign="right",
    )

    # Log the table
    logger.info("\n" + table)
    logger.info(f"\n{'='*100}\n")

    return results_df


def main() -> None:
    """Main function to run the multi-model training pipeline."""
    try:
        logger.info("Starting multi-model training pipeline...")

        # Load dataset
        dataset_path = (
            get_project_root()
            / "data"
            / "processed"
            / "dataset_news_days.csv.gz"
        )
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {dataset_path}. "
                "Run: python -m src.features.data_pipeline"
            )

        logger.info(f"Loading dataset from {dataset_path}")
        df = pd.read_csv(dataset_path)
        logger.info(
            f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns"
        )

        # Validate dataset
        required_cols = {"target_class", "r_OC"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Check for date column (may be named differently)
        date_cols = [col for col in df.columns if "date" in col.lower()]
        if not date_cols:
            logger.warning(
                "No date column found, using index for temporal splitting"
            )
            df = df.reset_index()
            if "index" in df.columns:
                df = df.rename(columns={"index": "trading_date"})
        else:
            # Standardize date column name
            date_col = date_cols[0]
            if date_col != "trading_date":
                df = df.rename(columns={date_col: "trading_date"})

        # Set up run context
        with RunContext("compare") as run:
            logger.info(f"Run folder: {run.run_folder}")

            # Configure PCA
            pca_config = PCAConfig(
                n_components=0.95,
                apply_to_embeddings=True,
                apply_to_all_features=False,
                whiten=False,
                random_state=42,
            )

            # Use run's plot directory
            plot_dir = run.plots_dir

            # Configure Optuna tuning
            optuna_config = OptunaConfig(
                n_trials=3,  # Default trials for all models
                timeout=None,  # No timeout
                show_progress_bar=True,
                seed=42,
                # Reduce trials for slow models
                model_trials={},
            )

            # Train all models with threshold optimization, tuning, and ensemble
            results = train_models_walk_forward(
                df,
                pca_config=pca_config,
                optimize_thresholds=True,
                optuna_config=optuna_config,  # Centralized Optuna configuration
                include_ensemble=True,
                save_plots=True,  # Save prediction vs actuals plots
                plot_dir=plot_dir,  # Save to run's plots folder
                use_position_sizing=True,  # Enable Paleologo position sizing
                position_config=create_paleologo_config(
                    sizing_method="risk_parity",  # Paleologo's preferred method
                    max_position_size=0.25,  # Conservative 25% max position
                    target_leverage=1.0,
                ),
            )

            # Save results
            results_path = run.get_output_path("multi_model_comparison.csv")
            results.to_csv(results_path, index=False)
            logger.info(f"Results saved to: {results_path}")

            # Log summary
            logger.info("\n=== Pipeline Summary ===")
            logger.info(
                f"Total models evaluated: {results['model'].nunique()}"
            )
            logger.info(f"Total splits: {results['wf_split'].nunique()}")

            # Show best performing model
            test_results = results[results["split"] == "test"]
            if not test_results.empty:
                best_model = test_results.loc[test_results["sharpe"].idxmax()]
                logger.info(
                    f"Best model: {best_model['model']} (Sharpe: {best_model['sharpe']:.3f})"
                )

            logger.info("✅ Pipeline completed successfully!")

    except Exception as e:
        logger.error(f"❌ Pipeline failed: {e}")
        logger.error("Check the logs above for details")
        raise


if __name__ == "__main__":
    main()
