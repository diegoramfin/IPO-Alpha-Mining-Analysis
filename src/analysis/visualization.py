"""
Visualize model predictions vs actual returns to assess overfitting.

This script creates diagnostic plots to evaluate model performance:
- Scatter plots of predictions vs actuals for train/val/test
- Residual analysis
- Distribution comparisons
- Performance metrics by split
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.utils.run_manager import RunContext

logger = logging.getLogger(__name__)


def load_predictions_with_splits(run_folder: Path) -> pd.DataFrame:
    """Load predictions with split labels.

    Args:
        run_folder: Path to run folder containing predictions.csv
    """
    pred_path = run_folder / "predictions.csv"

    if not pred_path.exists():
        raise FileNotFoundError(
            f"Predictions file not found at {pred_path}. "
            "Run: python -m src.models.train_models first."
        )

    df = pd.read_csv(pred_path)
    df["trading_date"] = pd.to_datetime(df["trading_date"])

    return df


def calculate_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    """Calculate classification metrics for direction predictions."""
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                 recall_score)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Per-class metrics
    precision_per_class = precision_score(
        y_true, y_pred, average=None, zero_division=0
    )
    recall_per_class = recall_score(
        y_true, y_pred, average=None, zero_division=0
    )
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "precision_per_class": precision_per_class,
        "recall_per_class": recall_per_class,
        "f1_per_class": f1_per_class,
    }


def calculate_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    """Calculate regression metrics for continuous predictions."""
    r2 = r2_score(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    corr = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else 0.0

    return {"r2": r2, "mae": mae, "rmse": rmse, "correlation": corr}


def plot_single_model_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str, output_path: Path
) -> None:
    """Create prediction vs actuals plot for a single classification model.

    Args:
        y_true: Actual class labels (0=Strong Down, 1=Neutral, 2=Strong Up)
        y_pred: Predicted class labels
        model_name: Name of the model
        output_path: Path to save the plot
    """
    from sklearn.metrics import confusion_matrix

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(
        f"{model_name} - Classification Performance",
        fontsize=16,
        fontweight="bold",
    )

    # Class labels mapping
    class_labels = ["Strong Down", "Neutral", "Strong Up"]
    class_colors = ["#e74c3c", "#f39c12", "#2ecc71"]

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    ax = axes[0, 0]
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(3),
        yticks=np.arange(3),
        xticklabels=class_labels,
        yticklabels=class_labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Confusion Matrix",
    )

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    # 2. Class Distribution Comparison
    ax = axes[0, 1]
    true_counts = np.bincount(y_true, minlength=3)
    pred_counts = np.bincount(y_pred, minlength=3)

    x = np.arange(3)
    width = 0.35

    ax.bar(
        x - width / 2,
        true_counts,
        width,
        label="Actual",
        alpha=0.7,
        color=class_colors,
    )
    ax.bar(
        x + width / 2,
        pred_counts,
        width,
        label="Predicted",
        alpha=0.5,
        color="gray",
    )
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title("Class Distribution")
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Per-class Accuracy
    ax = axes[1, 0]
    per_class_acc = []
    for i in range(3):
        mask = y_true == i
        if mask.sum() > 0:
            acc = (y_pred[mask] == i).mean()
            per_class_acc.append(acc)
        else:
            per_class_acc.append(0.0)

    bars = ax.bar(class_labels, per_class_acc, color=class_colors, alpha=0.7)
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-Class Accuracy")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # Add value labels on bars
    for bar, acc in zip(bars, per_class_acc):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.01,
            f"{acc:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # 4. Overall Metrics
    ax = axes[1, 1]
    metrics = calculate_classification_metrics(y_true, y_pred)

    metrics_text = (
        f"N = {len(y_true)}\n"
        f"Accuracy = {metrics['accuracy']:.4f}\n"
        f"Precision (weighted) = {metrics['precision']:.4f}\n"
        f"Recall (weighted) = {metrics['recall']:.4f}\n"
        f"F1 (weighted) = {metrics['f1']:.4f}"
    )

    ax.text(
        0.1,
        0.5,
        metrics_text,
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="center",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Overall Metrics")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"  Saved classification plot: {output_path.name}")


def plot_predictions_vs_actuals(df: pd.DataFrame, output_dir: Path) -> None:
    """Create comprehensive prediction vs actual plots."""

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(
        "Model Predictions vs Actual Returns: Overfitting Analysis",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    splits = ["train", "val", "test"]
    colors = {"train": "#2ecc71", "val": "#3498db", "test": "#e74c3c"}

    # Row 1: Scatter plots for each split
    for idx, split in enumerate(splits):
        ax = axes[0, idx]
        split_data = df[df["split"] == split]

        if len(split_data) == 0:
            ax.text(0.5, 0.5, f"No {split} data", ha="center", va="center")
            ax.set_title(f"{split.upper()} Set")
            continue

        # Determine if this is classification or regression
        if "target_class" in split_data.columns:
            # Classification: use class labels
            y_true = split_data["target_class"].values
            y_pred = split_data["prediction"].values

            # Scatter plot for classification (show class distribution)
            unique_classes = np.unique(y_true)
            colors = ["#2ecc71", "#3498db", "#e74c3c"]

            for i, cls in enumerate(unique_classes):
                mask = y_true == cls
                ax.scatter(
                    y_true[mask],
                    y_pred[mask],
                    alpha=0.4,
                    s=20,
                    color=colors[int(cls) % len(colors)],
                    label=f"Class {cls}",
                    edgecolors="none",
                )
        else:
            # Regression: use continuous values
            y_true = split_data["r_OC"].values
            y_pred = split_data["prediction"].values

            # Traditional scatter plot
            ax.scatter(
                y_true,
                y_pred,
                alpha=0.4,
                s=20,
                color=colors[split],
                edgecolors="none",
            )

        # Perfect prediction line
        lim_min = min(y_true.min(), y_pred.min())
        lim_max = max(y_true.max(), y_pred.max())
        ax.plot(
            [lim_min, lim_max],
            [lim_min, lim_max],
            "k--",
            lw=2,
            alpha=0.5,
            label="Perfect prediction",
        )

        # Calculate metrics based on task type
        if "target_class" in split_data.columns:
            metrics = calculate_classification_metrics(y_true, y_pred)
            metrics_text = (
                f"N = {len(split_data)}\n"
                f"Accuracy = {metrics['accuracy']:.4f}\n"
                f"F1 (weighted) = {metrics['f1']:.4f}\n"
                f"Precision = {metrics['precision']:.4f}\n"
                f"Recall = {metrics['recall']:.4f}"
            )
            ylabel = "Predicted Class"
            xlabel = "Actual Class"
        else:
            # Fallback to regression metrics
            metrics = calculate_regression_metrics(y_true, y_pred)
            metrics_text = (
                f"N = {len(split_data)}\n"
                f"R² = {metrics['r2']:.4f}\n"
                f"Corr = {metrics['correlation']:.4f}\n"
                f"MAE = {metrics['mae']:.4f}\n"
                f"RMSE = {metrics['rmse']:.4f}"
            )
            ylabel = "Predicted Return"
            xlabel = "Actual Return (r_OC)"
        ax.text(
            0.05,
            0.95,
            metrics_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"{split.upper()} Set", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    # Row 2: Residual plots
    for idx, split in enumerate(splits):
        ax = axes[1, idx]
        split_data = df[df["split"] == split]

        if len(split_data) == 0:
            continue

        # Determine data type and handle accordingly
        if "target_class" in split_data.columns:
            # Classification data
            y_true = split_data["target_class"].values
            y_pred = split_data["prediction"].values
            residuals = None  # No residuals for classification
        else:
            # Regression data
            y_true = split_data["r_OC"].values
            y_pred = split_data["prediction"].values
            residuals = y_true - y_pred

        if residuals is not None:
            # Regression: residual scatter
            ax.scatter(
                y_pred,
                residuals,
                alpha=0.4,
                s=20,
                color=colors[split],
                edgecolors="none",
            )
            ax.axhline(y=0, color="k", linestyle="--", lw=2, alpha=0.5)

            # Add statistics
            res_mean = np.mean(residuals)
            res_std = np.std(residuals)
            ax.axhline(
                y=res_mean,
                color="red",
                linestyle="-",
                lw=1,
                alpha=0.7,
                label=f"Mean: {res_mean:.4f}",
            )
            ax.axhline(
                y=res_mean + 2 * res_std,
                color="orange",
                linestyle=":",
                lw=1,
                alpha=0.7,
            )
            ax.axhline(
                y=res_mean - 2 * res_std,
                color="orange",
                linestyle=":",
                lw=1,
                alpha=0.7,
                label=f"±2σ: {res_std:.4f}",
            )

            ax.set_xlabel("Predicted Return", fontsize=10)
            ax.set_ylabel("Residual (Actual - Predicted)", fontsize=10)
            ax.set_title(
                f"{split.upper()} Residuals", fontsize=12, fontweight="bold"
            )
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
        else:
            # Classification: show prediction confidence distribution
            ax.text(
                0.5,
                0.5,
                f"Classification Task\nNo residuals for {split.upper()}",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.set_title(
                f"{split.upper()} - Classification",
                fontsize=12,
                fontweight="bold",
            )

    plt.tight_layout()
    output_path = output_dir / "predictions_vs_actuals.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✓ Saved: {output_path}")
    plt.close()


def plot_distribution_comparison(df: pd.DataFrame, output_dir: Path) -> None:
    """Compare distributions of predictions vs actuals."""

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        "Distribution Comparison: Predictions vs Actuals",
        fontsize=14,
        fontweight="bold",
    )

    splits = ["train", "val", "test"]

    for idx, split in enumerate(splits):
        ax = axes[idx]
        split_data = df[df["split"] == split]

        if len(split_data) == 0:
            continue

        # Determine data type and handle accordingly
        if "target_class" in split_data.columns:
            # Classification data
            y_true = split_data["target_class"].values
            y_pred = split_data["prediction"].values

            # Class distribution histograms
            ax.hist(
                y_true,
                bins=np.arange(4) - 0.5,
                alpha=0.5,
                label="Actual",
                color="blue",
                density=True,
            )
            ax.hist(
                y_pred,
                bins=np.arange(4) - 0.5,
                alpha=0.5,
                label="Predicted",
                color="red",
                density=True,
            )
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(
                ["Strong Down", "Neutral", "Strong Up"],
                rotation=45,
                ha="right",
            )

            # Add statistics
            true_dist = np.bincount(y_true, minlength=3) / len(y_true)
            pred_dist = np.bincount(y_pred, minlength=3) / len(y_pred)
            stats_text = (
                f"Actual: {['%.2f' % x for x in true_dist]}\n"
                f"Predicted: {['%.2f' % x for x in pred_dist]}"
            )
            ax.text(
                0.05,
                0.95,
                stats_text,
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )
        else:
            # Regression data
            y_true = split_data["r_OC"].values
            y_pred = split_data["prediction"].values

            # Traditional histograms
            ax.hist(
                y_true,
                bins=50,
                alpha=0.5,
                label="Actual",
                color="blue",
                density=True,
            )
            ax.hist(
                y_pred,
                bins=50,
                alpha=0.5,
                label="Predicted",
                color="red",
                density=True,
            )

            # Add statistics
            stats_text = (
                f"Actual: μ={np.mean(y_true):.4f}, σ={np.std(y_true):.4f}\n"
                f"Predicted: μ={np.mean(y_pred):.4f}, σ={np.std(y_pred):.4f}"
            )
        ax.text(
            0.05,
            0.95,
            stats_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
        ax.set_ylabel("Density")
        ax.set_title(f"{split.upper()} Set")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "distribution_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✓ Saved: {output_path}")
    plt.close()


def plot_metrics_comparison(df: pd.DataFrame, output_dir: Path) -> None:
    """Compare metrics across splits to detect overfitting."""

    splits = ["train", "val", "test"]
    metrics_data = []

    for split in splits:
        split_data = df[df["split"] == split]
        if len(split_data) == 0:
            continue

        # Determine data type and calculate metrics accordingly
        if "target_class" in split_data.columns:
            # Classification data
            y_true = split_data["target_class"].values
            y_pred = split_data["prediction"].values
            metrics = calculate_classification_metrics(y_true, y_pred)
            metrics["n_samples"] = len(split_data)
            metrics["split"] = split
        else:
            # Regression data
            y_true = split_data["r_OC"].values
            y_pred = split_data["prediction"].values
            metrics = calculate_regression_metrics(y_true, y_pred)
            metrics["n_samples"] = len(split_data)
            metrics["split"] = split

        metrics_data.append(metrics)

    metrics_df = pd.DataFrame(metrics_data)

    # Create bar plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Performance Metrics Across Splits: Overfitting Detection",
        fontsize=14,
        fontweight="bold",
    )

    # Determine task type and set appropriate metrics and labels
    if "target_class" in df.columns:
        # Classification task
        metric_names = ["accuracy", "precision", "recall", "f1"]
        metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
        fig.suptitle(
            "Classification Performance Across Splits: Overfitting Detection",
            fontsize=14,
            fontweight="bold",
        )
    else:
        # Regression task
        metric_names = ["r2", "correlation", "mae", "rmse"]
        metric_labels = ["R² Score", "Correlation", "MAE", "RMSE"]
        fig.suptitle(
            "Performance Metrics Across Splits: Overfitting Detection",
            fontsize=14,
            fontweight="bold",
        )
    colors_list = ["#2ecc71", "#3498db", "#e74c3c"]

    for idx, (metric, label) in enumerate(zip(metric_names, metric_labels)):
        ax = axes[idx // 2, idx % 2]

        bars = ax.bar(
            metrics_df["split"],
            metrics_df[metric],
            color=colors_list,
            alpha=0.7,
            edgecolor="black",
        )

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.4f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        ax.set_ylabel(label, fontsize=11)
        ax.set_xlabel("Split", fontsize=11)
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")

        # Add sample size annotations
        for i, (split, n) in enumerate(
            zip(metrics_df["split"], metrics_df["n_samples"])
        ):
            ax.text(
                i,
                ax.get_ylim()[0]
                + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                f"n={n}",
                ha="center",
                fontsize=8,
                style="italic",
            )

    plt.tight_layout()
    output_path = output_dir / "metrics_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✓ Saved: {output_path}")
    plt.close()

    # Print overfitting analysis based on task type
    logger.info("\n" + "=" * 80)
    if "target_class" in df.columns:
        logger.info("CLASSIFICATION OVERFITTING ANALYSIS")
    else:
        logger.info("REGRESSION OVERFITTING ANALYSIS")
    logger.info("=" * 80)

    if len(metrics_df) >= 2:
        if "target_class" in df.columns:
            # Classification analysis
            train_acc = (
                metrics_df[metrics_df["split"] == "train"]["accuracy"].values[
                    0
                ]
                if "train" in metrics_df["split"].values
                else None
            )
            val_acc = (
                metrics_df[metrics_df["split"] == "val"]["accuracy"].values[0]
                if "val" in metrics_df["split"].values
                else None
            )
            test_acc = (
                metrics_df[metrics_df["split"] == "test"]["accuracy"].values[0]
                if "test" in metrics_df["split"].values
                else None
            )

            logger.info("\nAccuracy Scores:")
            if train_acc is not None:
                logger.info(f"  Train: {train_acc:.4f}")
            if val_acc is not None:
                logger.info(f"  Val:   {val_acc:.4f}")
            if test_acc is not None:
                logger.info(f"  Test:  {test_acc:.4f}")

            if train_acc is not None and val_acc is not None:
                gap = train_acc - val_acc
                logger.info(f"\nTrain-Val Gap: {gap:.4f}")
                if gap > 0.1:
                    logger.info(
                        "⚠️  WARNING: Large train-val gap suggests overfitting"
                    )
                elif gap > 0.05:
                    logger.info(
                        "⚠️  CAUTION: Moderate train-val gap, "
                        "monitor for overfitting"
                    )
                else:
                    logger.info(
                        "✓ Good: Small train-val gap, "
                        "no significant overfitting"
                    )
        else:
            # Regression analysis (existing logic)
            train_r2 = (
                metrics_df[metrics_df["split"] == "train"]["r2"].values[0]
                if "train" in metrics_df["split"].values
                else None
            )
            val_r2 = (
                metrics_df[metrics_df["split"] == "val"]["r2"].values[0]
                if "val" in metrics_df["split"].values
                else None
            )
            test_r2 = (
                metrics_df[metrics_df["split"] == "test"]["r2"].values[0]
                if "test" in metrics_df["split"].values
                else None
            )

            logger.info("\nR² Scores:")
            if train_r2 is not None:
                logger.info(f"  Train: {train_r2:.4f}")
            if val_r2 is not None:
                logger.info(f"  Val:   {val_r2:.4f}")
            if test_r2 is not None:
                logger.info(f"  Test:  {test_r2:.4f}")

            if train_r2 is not None and val_r2 is not None:
                gap = train_r2 - val_r2
                logger.info(f"\nTrain-Val Gap: {gap:.4f}")
                if gap > 0.1:
                    logger.info(
                        "⚠️  WARNING: Large train-val gap suggests overfitting"
                    )
                elif gap > 0.05:
                    logger.info(
                        "⚠️  CAUTION: Moderate train-val gap, "
                        "monitor for overfitting"
                    )
                else:
                    logger.info(
                        "✓ Good: Small train-val gap, "
                        "no significant overfitting"
                    )

        if val_r2 is not None and test_r2 is not None:
            gap = val_r2 - test_r2
            logger.info(f"\nVal-Test Gap: {gap:.4f}")
            if abs(gap) < 0.05:
                logger.info("✓ Good: Val and test performance are consistent")
            else:
                logger.info(
                    "⚠️  Note: Val-test performance differs, "
                    "check data distribution"
                )

    logger.info("=" * 80 + "\n")


def plot_time_series_predictions(df: pd.DataFrame, output_dir: Path) -> None:
    """Plot predictions over time to see temporal patterns."""

    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    fig.suptitle(
        "Predictions Over Time by Split", fontsize=14, fontweight="bold"
    )

    splits = ["train", "val", "test"]

    for idx, split in enumerate(splits):
        ax = axes[idx]
        split_data = df[df["split"] == split].sort_values("trading_date")

        if len(split_data) == 0:
            continue

        # Determine data type and handle accordingly
        if "target_class" in split_data.columns:
            # Classification: show class predictions over time
            actual_classes = split_data["target_class"].values
            pred_classes = split_data["prediction"].values

            # Convert to class names for display
            class_names = ["Strong Down", "Neutral", "Strong Up"]
            class_colors = ["#e74c3c", "#f39c12", "#2ecc71"]

            # Plot actual classes as scatter
            for cls in [0, 1, 2]:
                mask = actual_classes == cls
                ax.scatter(
                    split_data["trading_date"][mask],
                    [cls] * mask.sum(),
                    alpha=0.6,
                    s=20,
                    color=class_colors[cls],
                    label=f"Actual {class_names[cls]}",
                    marker="o",
                )

            # Plot predicted classes with different markers
            for cls in [0, 1, 2]:
                mask = pred_classes == cls
                ax.scatter(
                    split_data["trading_date"][mask],
                    [cls + 0.1] * mask.sum(),  # Slight offset for visibility
                    alpha=0.4,
                    s=15,
                    color=class_colors[cls],
                    label=f"Pred {class_names[cls]}",
                    marker="x",
                )

            ax.set_ylabel("Class")
            ax.set_yticks([0, 1, 2])
            ax.set_yticklabels(class_names)
            ax.set_ylim(-0.2, 2.2)

        else:
            # Regression: traditional time series plot
            ax.scatter(
                split_data["trading_date"],
                split_data["r_OC"],
                alpha=0.4,
                s=15,
                color="blue",
                label="Actual",
                marker="o",
            )
            ax.scatter(
                split_data["trading_date"],
                split_data["prediction"],
                alpha=0.4,
                s=15,
                color="red",
                label="Predicted",
                marker="x",
            )
            ax.axhline(y=0, color="black", linestyle="--", lw=1, alpha=0.5)
            ax.set_ylabel("Return")
        ax.set_title(f"{split.upper()} Set", fontsize=12, fontweight="bold")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)

        if idx == 2:
            ax.set_xlabel("Trading Date", fontsize=10)

    plt.tight_layout()
    output_path = output_dir / "time_series_predictions.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✓ Saved: {output_path}")
    plt.close()


def main(run_folder: Path | None = None) -> None:
    """Main entry point for plot generation.

    Args:
        run_folder: Optional path to run folder. If None, creates
            new run folder.
    """
    if run_folder is not None:
        # Use provided run folder (called from pipeline)
        from src.utils.run_manager import setup_run_logging

        setup_run_logging(run_folder)
        _generate_plots(run_folder)
    else:
        # Create new run folder (standalone execution)
        with RunContext("prod") as run:
            _generate_plots(run.run_folder)


def _generate_plots(run_folder: Path) -> None:
    """Generate all diagnostic plots."""
    output_dir = run_folder / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 80)
    logger.info("PREDICTION ANALYSIS: OVERFITTING DETECTION")
    logger.info("=" * 80)

    # Load predictions with split labels
    logger.info("\nLoading predictions...")
    df = load_predictions_with_splits(run_folder)

    logger.info(f"Total predictions: {len(df)}")
    logger.info(f"Splits: {df['split'].value_counts().to_dict()}")
    logger.info(f"Walk-forward splits: {df['wf_split'].unique().tolist()}")

    # Generate plots
    logger.info("\nGenerating diagnostic plots...")
    plot_predictions_vs_actuals(df, output_dir)
    plot_distribution_comparison(df, output_dir)
    plot_metrics_comparison(df, output_dir)
    plot_time_series_predictions(df, output_dir)

    logger.info("\n" + "=" * 80)
    logger.info("ANALYSIS COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nAll plots saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate prediction analysis plots"
    )
    parser.add_argument(
        "--run-folder",
        type=str,
        default=None,
        help="Path to run folder (creates new one if not provided)",
    )
    args = parser.parse_args()

    run_folder = Path(args.run_folder) if args.run_folder else None
    main(run_folder)
