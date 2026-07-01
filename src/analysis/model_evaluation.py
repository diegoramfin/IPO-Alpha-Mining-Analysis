from __future__ import annotations

import argparse
import ast
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.run_manager import RunContext, get_project_root

logger = logging.getLogger(__name__)
sns.set_style("whitegrid")


def load_data(proc_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(proc_dir / "dataset_news_days.csv.gz")
    df["trading_date"] = pd.to_datetime(df["trading_date"])

    results = pd.read_csv(proc_dir / "results_summary.csv")

    return df, results


def print_performance_summary(results: pd.DataFrame) -> None:
    logger.info("\n" + "=" * 80)
    logger.info("PERFORMANCE SUMMARY")
    logger.info("=" * 80)

    # Check if walk-forward
    if "wf_split" in results.columns:
        logger.info("(Averaged across walk-forward splits)")
        # Aggregate across walk-forward splits
        agg_results = (
            results.groupby(["model", "split"])
            .agg(
                {
                    "mean": "mean",
                    "sharpe": "mean",
                    "sharpe_annual": "mean",
                    "hit_rate": "mean",
                    "n": "sum",
                }
            )
            .reset_index()
        )
    else:
        agg_results = results

    for split in ["train", "val", "test"]:
        split_data = agg_results[agg_results["split"] == split]
        if len(split_data) == 0:
            continue
        logger.info(f"\n{split.upper()} SET:")
        logger.info("-" * 80)

        for _, row in split_data.iterrows():
            logger.info(
                f"  {row['model']:20s} | "
                f"Mean: {row['mean']:+.4f} | "
                f"Sharpe: {row['sharpe']:+.4f} | "
                f"Sharpe Annual: {row['sharpe_annual']:+.4f} | "
                f"Hit Rate: {row['hit_rate']:.3f}"
            )


def print_class_imbalance(results: pd.DataFrame, df: pd.DataFrame) -> None:
    """Print class imbalance analysis for bullish vs bearish events."""
    logger.info("\n" + "=" * 80)
    logger.info("CLASS IMBALANCE ANALYSIS (Bullish vs Bearish)")
    logger.info("=" * 80)

    # Calculate from raw data
    for split_name, years in [
        ("train", [2021, 2022]),
        ("val", [2023]),
        ("test", [2024]),
    ]:
        split_data = df[df["year"].isin(years)]
        n_total = len(split_data)
        n_bullish = int((split_data["r_OC"] > 0).sum())
        n_bearish = n_total - n_bullish
        pct_bullish = n_bullish / n_total * 100 if n_total > 0 else 0
        pct_bearish = n_bearish / n_total * 100 if n_total > 0 else 0
        imbalance_ratio = (
            n_bearish / n_bullish if n_bullish > 0 else float("inf")
        )

        logger.info(f"\n{split_name.upper()}:")
        logger.info(f"  Total events:        {n_total:>4}")
        logger.info(
            f"  Bullish (r_OC > 0):  {n_bullish:>4}  ({pct_bullish:>5.1f}%)"
        )
        logger.info(
            f"  Bearish (r_OC ≤ 0):  {n_bearish:>4}  ({pct_bearish:>5.1f}%)"
        )
        logger.info(f"  Imbalance ratio:     {imbalance_ratio:>4.2f}:1")


def print_model_metrics(results: pd.DataFrame) -> None:
    """Print R² and confusion matrix metrics for the model."""
    logger.info("\n" + "=" * 80)
    logger.info("MODEL PERFORMANCE METRICS (R² & Confusion Matrix)")
    logger.info("=" * 80)

    # Dynamically detect the ML model (not a baseline)
    baseline_models = {"always_long", "always_short", "gap_direction"}
    model_results = results[~results["model"].isin(baseline_models)].copy()

    if model_results.empty:
        logger.info("No model results found.")
        return

    ml_model_name = model_results["model"].iloc[0]
    logger.info(f"Model: {ml_model_name}")

    # Check if walk-forward
    if "wf_split" in model_results.columns:
        logger.info("(Averaged across walk-forward splits)\n")
        # Aggregate metrics
        agg_metrics = (
            model_results.groupby("split")
            .agg(
                {
                    "r2_score": "mean",
                    "rmse": "mean",
                    "accuracy": "mean",
                    "precision_weighted": "mean",
                    "recall_weighted": "mean",
                    "f1_weighted": "mean",
                }
            )
            .reset_index()
        )
    else:
        agg_metrics = model_results

    for _, row in agg_metrics.iterrows():
        split = row["split"].upper()
        logger.info(f"{split} SET:")
        logger.info("-" * 80)
        logger.info(f"  R² Score:           {row['r2_score']:>8.4f}")
        logger.info(f"  RMSE:               {row['rmse']:>8.4f}")
        cm_raw = row.get("confusion_matrix")
        if isinstance(cm_raw, str):
            try:
                cm = ast.literal_eval(cm_raw)
            except (ValueError, SyntaxError):
                cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        elif cm_raw is None or pd.isna(cm_raw):
            cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        else:
            cm = cm_raw
        logger.info("  Confusion Matrix (rows=actual, cols=predicted):")
        logger.info("    Down    Neutral    Up")
        logger.info(f"    [{cm[0][0]:>3}, {cm[0][1]:>3}, {cm[0][2]:>3}]  Down")
        logger.info(
            f"    [{cm[1][0]:>3}, {cm[1][1]:>3}, {cm[1][2]:>3}]  Neutral"
        )
        logger.info(f"    [{cm[2][0]:>3}, {cm[2][1]:>3}, {cm[2][2]:>3}]  Up")
        logger.info(f"  Accuracy:           {row['accuracy']:>8.3f}")
        logger.info(f"  Precision (wtd):    {row['precision_weighted']:>8.3f}")
        logger.info(f"  Recall (wtd):       {row['recall_weighted']:>8.3f}")
        logger.info(f"  F1 (wtd):           {row['f1_weighted']:>8.3f}")
        logger.info("")


def print_model_comparison(results: pd.DataFrame) -> None:
    logger.info("\n" + "=" * 80)
    logger.info("MODEL VS BASELINES COMPARISON (Test Set)")
    logger.info("=" * 80)

    # Check if walk-forward
    if "wf_split" in results.columns:
        logger.info("(Averaged across walk-forward splits)\n")
        # Aggregate across walk-forward splits
        test_results = (
            results[results["split"] == "test"]
            .groupby("model")
            .agg(
                {
                    "mean": "mean",
                    "sharpe": "mean",
                    "sharpe_annual": "mean",
                    "hit_rate": "mean",
                    "n": "sum",
                }
            )
            .reset_index()
        )
    else:
        test_results = results[results["split"] == "test"].copy()

    test_results = test_results.sort_values("sharpe", ascending=False)

    logger.info(
        f"{'Model':<22} {'Mean Return':>13} {'Sharpe':>10} "
        f"{'Annual Sharpe':>14} {'Hit Rate':>11}"
    )
    logger.info("-" * 80)

    for _, row in test_results.iterrows():
        logger.info(
            f"{row['model']:<22} {row['mean']:>13.4f} "
            f"{row['sharpe']:>10.4f} "
            f"{row['sharpe_annual']:>14.4f} "
            f"{row['hit_rate']:>11.3f}"
        )

    # Dynamically find the ML model (not a baseline)
    baseline_models = {"always_long", "always_short", "gap_direction"}
    ml_models = test_results[~test_results["model"].isin(baseline_models)]

    if len(ml_models) == 0:
        logger.info("\n⚠️  No ML model results found for comparison")
        return

    ml_model = ml_models.iloc[0]
    ml_model_name = ml_model["model"]
    always_short = test_results[test_results["model"] == "always_short"].iloc[
        0
    ]

    logger.info("\n" + "=" * 80)
    logger.info("KEY FINDINGS:")
    logger.info("-" * 80)

    sharpe_diff = ml_model["sharpe"] - always_short["sharpe"]
    mean_diff = ml_model["mean"] - always_short["mean"]

    logger.info(
        f"  {ml_model_name} Sharpe vs Always Short:       {sharpe_diff:>+8.4f}"
    )
    logger.info(
        f"  {ml_model_name} Mean Return vs Always Short:  "
        f"{mean_diff:>+8.4f}"
    )

    if abs(sharpe_diff) < 0.05:
        logger.info(
            f"⚠️  {ml_model_name} provides NO meaningful "
            "improvement over 'always short' baseline"
        )
    elif sharpe_diff > 0:
        logger.info(
            f"✓ {ml_model_name} slightly outperforms 'always short' baseline"
        )
    else:
        logger.info(
            f"⚠️  {ml_model_name} underperforms 'always short' baseline"
        )


def print_yearly_analysis(df: pd.DataFrame) -> None:
    logger.info("\n" + "=" * 80)
    logger.info("YEARLY PERFORMANCE BREAKDOWN")
    logger.info("=" * 80)

    yearly = (
        df.groupby("year")
        .agg({"r_OC": ["count", "mean", "std"], "r_CO": "mean"})
        .round(4)
    )

    yearly.columns = ["_".join(col).strip() for col in yearly.columns.values]
    yearly = yearly.reset_index()

    logger.info(
        f"\n{'Year':<8} {'N':>6} {'Mean r_OC':>13} "
        f"{'Std r_OC':>13} {'Mean r_CO':>13}"
    )
    logger.info("-" * 80)

    for _, row in yearly.iterrows():
        logger.info(
            f"{int(row['year']):<8} {int(row['r_OC_count']):>6} "
            f"{row['r_OC_mean']:>13.4f} "
            f"{row['r_OC_std']:>13.4f} "
            f"{row['r_CO_mean']:>13.4f}"
        )


def print_volatility_regime_analysis(df: pd.DataFrame) -> None:
    logger.info("\n" + "=" * 80)
    logger.info("VOLATILITY REGIME ANALYSIS")
    logger.info("=" * 80)

    df_vol = df.dropna(subset=["vol20_cc", "r_OC"]).copy()
    vol_median = df_vol["vol20_cc"].median()

    df_vol["regime"] = np.where(
        df_vol["vol20_cc"] > vol_median, "high_vol", "low_vol"
    )

    regime_stats = (
        df_vol.groupby("regime")["r_OC"].agg(["count", "mean", "std"]).round(4)
    )

    logger.info(f"\n  Volatility Median: {vol_median:.4f}")
    logger.info(
        f"\n{'Regime':<14} {'N':>6} {'Mean r_OC':>13} {'Std r_OC':>13}"
    )
    logger.info("-" * 80)

    for regime, row in regime_stats.iterrows():
        logger.info(
            f"{regime:<14} {int(row['count']):>6} "
            f"{row['mean']:>13.4f} {row['std']:>13.4f}"
        )


def create_performance_plots(results: pd.DataFrame, output_dir: Path) -> None:
    logger.info("\n" + "=" * 80)
    logger.info("GENERATING PERFORMANCE PLOTS")
    logger.info("=" * 80)

    # Check if walk-forward results (has wf_split column)
    if "wf_split" in results.columns:
        # Aggregate across walk-forward splits
        agg_results = (
            results.groupby(["model", "split"])
            .agg(
                {
                    "mean": "mean",
                    "sharpe": "mean",
                    "hit_rate": "mean",
                    "vol": "mean",
                }
            )
            .reset_index()
        )
    else:
        agg_results = results

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = ["mean", "sharpe", "hit_rate", "vol"]
    titles = ["Mean Return", "Sharpe Ratio", "Hit Rate", "Volatility"]

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx // 2, idx % 2]

        pivot = agg_results.pivot(
            index="model", columns="split", values=metric
        )
        # Only use columns that exist
        available_cols = [
            c for c in ["train", "val", "test"] if c in pivot.columns
        ]
        if available_cols:
            pivot = pivot[available_cols]

        pivot.plot(kind="bar", ax=ax, rot=45)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(metric)
        ax.legend(title="Split")
        ax.grid(axis="y", alpha=0.3)

        if metric == "hit_rate":
            ax.axhline(
                0.5, color="red", linestyle="--", linewidth=1, label="Random"
            )

    plt.tight_layout()
    plot_path = output_dir / "performance_summary.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    logger.info(f"✓ Saved: {plot_path}")
    plt.close()


def create_cumulative_returns_plot(
    df: pd.DataFrame,
    results: pd.DataFrame,
    output_dir: Path,
    run_folder: Path | None = None,
) -> None:
    """Create cumulative log returns plot for model vs baselines.

    Uses equal-weight portfolio allocation.
    """
    logger.info("Creating cumulative returns plot...")

    # Dynamically detect ML model name from results
    baseline_models = {"always_long", "always_short", "gap_direction"}
    ml_models = results[~results["model"].isin(baseline_models)]
    ml_model_name = (
        ml_models["model"].iloc[0] if len(ml_models) > 0 else "Model"
    )

    # Try to load predictions from run folder first, then fallback
    if run_folder is not None:
        pred_path = run_folder / "predictions.csv"
    else:
        pred_path = output_dir.parent / "processed" / "predictions.csv"

    if not pred_path.exists():
        logger.info(
            "  No predictions file found - skipping cumulative returns plot"
        )
        return

    predictions = pd.read_csv(pred_path)
    predictions["trading_date"] = pd.to_datetime(predictions["trading_date"])
    predictions = predictions.sort_values("trading_date")

    # Calculate position sizing with equal-weight portfolio allocation
    # Count trades per day for position sizing
    trading_dates = predictions["trading_date"]
    trades_per_day = trading_dates.map(trading_dates.value_counts())
    position_size = 1.0 / trades_per_day.values

    # Get returns and predictions
    y_true = predictions["r_OC"].values
    y_pred = predictions["prediction"].values
    r_CO = predictions["r_CO"].values

    # Apply equal-weight allocation to all strategies
    # Always long: position_size × return
    always_long_returns = position_size * y_true

    # Always short: -position_size × return
    always_short_returns = -position_size * y_true

    # Gap direction: sign(r_CO) × position_size × return
    gap_sign = np.where(r_CO > 0, 1.0, -1.0)
    gap_returns = gap_sign * position_size * y_true

    # Model returns: sign(y_pred) × position_size × return
    model_sign = np.where(y_pred > 0, 1.0, -1.0)
    model_returns = model_sign * position_size * y_true

    # Calculate cumulative returns
    fig, ax = plt.subplots(figsize=(14, 7))

    dates = predictions["trading_date"]

    # Plot cumulative returns
    ax.plot(
        dates,
        np.cumsum(always_long_returns),
        label="Always Long",
        linewidth=2,
        alpha=0.7,
        linestyle="--",
    )
    ax.plot(
        dates,
        np.cumsum(always_short_returns),
        label="Always Short",
        linewidth=2.5,
        alpha=0.8,
    )
    ax.plot(
        dates,
        np.cumsum(gap_returns),
        label="Gap Direction",
        linewidth=2,
        alpha=0.7,
        linestyle=":",
    )
    ax.plot(
        dates,
        np.cumsum(model_returns),
        label=f"{ml_model_name} Model",
        linewidth=3,
        alpha=0.9,
        color="darkgreen",
    )

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Cumulative Return (Equal-Wt Portfolio)", fontsize=12)
    ax.set_title(
        "Cumulative Returns Over Time (Walk-Forward Test Sets)\n"
        "Equal-Weight Allocation Across Concurrent Trades",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)

    # Add final values as text
    final_model = np.cumsum(model_returns)[-1]
    final_short = np.cumsum(always_short_returns)[-1]
    ax.text(
        0.02,
        0.02,
        f"Final Returns:\nModel: {final_model:.3f}\n"
        f"Always Short: {final_short:.3f}",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    plot_path = output_dir / "cumulative_returns.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    logger.info(f"✓ Saved: {plot_path}")
    plt.close()


def create_yearly_plots(df: pd.DataFrame, output_dir: Path) -> None:
    yearly = (
        df.groupby("year")
        .agg({"r_OC": ["count", "mean", "std"], "r_CO": "mean"})
        .round(4)
    )

    yearly.columns = ["_".join(col).strip() for col in yearly.columns.values]
    yearly = yearly.reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(
        yearly["year"], yearly["r_OC_mean"], alpha=0.7, edgecolor="black"
    )
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Mean r_OC")
    axes[0].set_title("Mean Open-to-Close Return by Year", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(
        yearly["year"],
        yearly["r_OC_count"],
        alpha=0.7,
        edgecolor="black",
        color="orange",
    )
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Number of News Days")
    axes[1].set_title("Sample Size by Year", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = output_dir / "yearly_analysis.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    logger.info(f"✓ Saved: {plot_path}")
    plt.close()


def create_return_distribution_plots(
    df: pd.DataFrame, output_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(df["r_CO"].dropna(), bins=50, alpha=0.7, edgecolor="black")
    axes[0].axvline(
        0, color="red", linestyle="--", linewidth=1.5, label="Zero"
    )
    axes[0].set_xlabel("r_CO (overnight gap)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title(
        "Distribution of Overnight Returns (r_CO)", fontweight="bold"
    )
    axes[0].legend()

    axes[1].hist(
        df["r_OC"].dropna(),
        bins=50,
        alpha=0.7,
        edgecolor="black",
        color="orange",
    )
    axes[1].axvline(
        0, color="red", linestyle="--", linewidth=1.5, label="Zero"
    )
    axes[1].set_xlabel("r_OC (open-to-close)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title(
        "Distribution of Open-to-Close Returns (r_OC)", fontweight="bold"
    )
    axes[1].legend()

    plt.tight_layout()
    plot_path = output_dir / "return_distributions.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    logger.info(f"✓ Saved: {plot_path}")
    plt.close()


def main(run_folder: Path | None = None) -> None:
    """Main entry point for results evaluation.

    Args:
        run_folder: Optional path to run folder. If None, creates
            new run folder.
    """
    if run_folder is not None:
        # Use provided run folder (called from pipeline)
        from src.utils.run_manager import setup_run_logging

        setup_run_logging(run_folder)
        _run_evaluation(run_folder)
    else:
        # Create new run folder (standalone execution)
        with RunContext("prod") as run:
            _run_evaluation(run.run_folder)


def _run_evaluation(run_folder: Path) -> None:
    """Execute the evaluation."""
    project_root = get_project_root()
    proc_dir = project_root / "data" / "processed"
    plots_dir = run_folder / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 80)
    logger.info("EVENT-DRIVEN INTRADAY PREDICTION: RESULTS EVALUATION")
    logger.info("=" * 80)

    # Load results from run folder if available, otherwise from processed dir
    results_path = run_folder / "results_summary.csv"
    if results_path.exists():
        results = pd.read_csv(results_path)
        df = pd.read_csv(proc_dir / "dataset_news_days.csv.gz")
        df["trading_date"] = pd.to_datetime(df["trading_date"])
    else:
        df, results = load_data(proc_dir)

    logger.info(f"\nDataset: {df.shape[0]} news-days")
    logger.info(
        f"Date range: {df['trading_date'].min().date()} to "
        f"{df['trading_date'].max().date()}"
    )

    print_performance_summary(results)
    print_class_imbalance(results, df)
    print_model_metrics(results)
    print_model_comparison(results)
    print_yearly_analysis(df)
    print_volatility_regime_analysis(df)

    create_performance_plots(results, plots_dir)
    create_yearly_plots(df, plots_dir)
    create_return_distribution_plots(df, plots_dir)
    create_cumulative_returns_plot(df, results, plots_dir, run_folder)

    logger.info("\n" + "=" * 80)
    logger.info("EVALUATION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nPlots saved to: {plots_dir}")
    logger.info("=" * 80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate model results")
    parser.add_argument(
        "--run-folder",
        type=str,
        default=None,
        help="Path to run folder (creates new one if not provided)",
    )
    args = parser.parse_args()

    run_folder = Path(args.run_folder) if args.run_folder else None
    main(run_folder)
