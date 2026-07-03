"""
EDA Script 2: Target Variable Analysis
======================================
Deep dive into potential target variables to inform:
- Regression vs Classification decision
- Class balance considerations
- Target transformations needed

Goal: Determine optimal modeling approach for returns
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")


def load_data():
    """Load processed dataset with target variables."""
    dataset_file = PROCESSED_DIR / "dataset_news_days.csv.gz"
    if dataset_file.exists():
        df = pd.read_csv(dataset_file, compression="gzip")
        return df
    else:
        print(
            "Processed dataset not found. Using raw data to compute returns."
        )
        return None


def analyze_return_distribution(df, col="r_CO"):
    """Analyze the distribution of returns."""
    returns = df[col].dropna()

    print(f"\n{'='*60}")
    print(f"RETURN DISTRIBUTION: {col}")
    print(f"{'='*60}")

    print("\n📊 Basic Statistics:")
    print(f"   Count: {len(returns):,}")
    print(f"   Mean: {returns.mean():.6f}")
    print(f"   Std: {returns.std():.6f}")
    print(f"   Min: {returns.min():.4f}")
    print(f"   Max: {returns.max():.4f}")

    print("\n📈 Percentiles:")
    for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        print(f"   {p}th: {returns.quantile(p/100):.4f}")

    # Normality test
    if len(returns) > 5000:
        sample = returns.sample(5000, random_state=42)
    else:
        sample = returns
    stat, p_value = stats.shapiro(sample)
    print("\n📉 Normality Test (Shapiro-Wilk):")
    print(f"   Statistic: {stat:.4f}")
    print(f"   P-value: {p_value:.2e}")
    print(f"   Normal: {'No' if p_value < 0.05 else 'Yes'}")

    # Skewness and Kurtosis
    print("\n📐 Shape:")
    print(f"   Skewness: {returns.skew():.4f}")
    print(f"   Kurtosis: {returns.kurtosis():.4f}")

    return returns


def classification_analysis(returns, thresholds=[0.0, 0.02, 0.05]):
    """Analyze different classification schemes."""
    print(f"\n{'='*60}")
    print("CLASSIFICATION SCHEME ANALYSIS")
    print(f"{'='*60}")

    # Binary classification (up/down)
    print("\n🔹 BINARY (Up vs Down):")
    up = (returns > 0).sum()
    down = (returns <= 0).sum()
    print(f"   Up (r > 0): {up:,} ({100*up/len(returns):.1f}%)")
    print(f"   Down (r ≤ 0): {down:,} ({100*down/len(returns):.1f}%)")
    print(f"   Balance ratio: {min(up, down)/max(up, down):.2f}")

    # 3-class classification with different thresholds
    for thresh in thresholds:
        if thresh == 0:
            continue
        print(f"\n🔹 3-CLASS (threshold = ±{thresh*100:.0f}%):")
        down_sig = (returns < -thresh).sum()
        neutral = ((returns >= -thresh) & (returns <= thresh)).sum()
        up_sig = (returns > thresh).sum()
        print(
            f"   Significant Down (r < -{thresh}): {down_sig:,} "
            f"({100*down_sig/len(returns):.1f}%)"
        )
        print(
            f"   Neutral (|r| ≤ {thresh}): {neutral:,} "
            f"({100*neutral/len(returns):.1f}%)"
        )
        print(
            f"   Significant Up (r > {thresh}): {up_sig:,} "
            f"({100*up_sig/len(returns):.1f}%)"
        )

    # Quintile classification
    print("\n🔹 QUINTILE (5-class):")
    quintiles = pd.qcut(returns, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        count = (quintiles == q).sum()
        print(f"   {q}: {count:,} ({100*count/len(returns):.1f}%)")


def visualize_target(returns, col_name):
    """Create visualizations for target variable."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Distribution histogram
    ax1 = axes[0, 0]
    clipped = returns.clip(-0.3, 0.3)
    ax1.hist(clipped, bins=100, edgecolor="black", alpha=0.7)
    ax1.axvline(x=0, color="red", linestyle="--", linewidth=2)
    ax1.axvline(
        x=returns.mean(),
        color="green",
        linestyle="--",
        label=f"Mean: {returns.mean():.4f}",
    )
    ax1.set_title(f"{col_name} Distribution")
    ax1.set_xlabel("Return")
    ax1.set_ylabel("Frequency")
    ax1.legend()

    # 2. QQ Plot
    ax2 = axes[0, 1]
    stats.probplot(returns.clip(-0.3, 0.3), dist="norm", plot=ax2)
    ax2.set_title("Q-Q Plot (Normal)")

    # 3. Box plot by bins
    ax3 = axes[1, 0]
    bins = pd.cut(
        returns,
        bins=[-np.inf, -0.05, -0.02, 0, 0.02, 0.05, np.inf],
        labels=[
            "<-5%",
            "-5% to -2%",
            "-2% to 0%",
            "0% to 2%",
            "2% to 5%",
            ">5%",
        ],
    )
    bin_counts = bins.value_counts().sort_index()
    bin_counts.plot(kind="bar", ax=ax3, edgecolor="black", alpha=0.7)
    ax3.set_title("Return Categories Distribution")
    ax3.set_xlabel("Return Category")
    ax3.set_ylabel("Count")
    ax3.tick_params(axis="x", rotation=45)

    # 4. Cumulative distribution
    ax4 = axes[1, 1]
    sorted_returns = np.sort(returns)
    cdf = np.arange(1, len(sorted_returns) + 1) / len(sorted_returns)
    ax4.plot(sorted_returns, cdf)
    ax4.axvline(x=0, color="red", linestyle="--", alpha=0.7)
    ax4.axhline(y=0.5, color="gray", linestyle=":", alpha=0.7)
    ax4.set_title("Cumulative Distribution Function")
    ax4.set_xlabel("Return")
    ax4.set_ylabel("CDF")
    ax4.set_xlim(-0.3, 0.3)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"target_{col_name}_analysis.png",
        dpi=150,
        bbox_inches="tight",
    )
    print(
        f"\n📊 Saved visualization to "
        f"{OUTPUT_DIR / f'target_{col_name}_analysis.png'}"
    )
    plt.close()


def main():
    print("Loading data...")
    df = load_data()

    if df is None:
        print("Cannot proceed without processed dataset.")
        return

    # Analyze primary target candidates
    target_cols = ["r_CO", "r_OC"] if "r_CO" in df.columns else []

    if not target_cols:
        print("No standard return columns found. Looking for alternatives...")
        return_cols = [
            c
            for c in df.columns
            if c.startswith("r_") or "return" in c.lower()
        ]
        print(f"Found: {return_cols}")
        target_cols = return_cols[:2]

    for col in target_cols:
        if col in df.columns:
            returns = analyze_return_distribution(df, col)
            classification_analysis(returns)
            visualize_target(returns, col)

    # Final metrics summary
    if "r_CO" in df.columns:
        returns_summary = df["r_CO"].dropna()
        print(f"\n{'='*60}")
        print("TARGET VARIABLE SUMMARY")
        print(f"{'='*60}")
        print("\n📊 r_CO Summary:")
        print(f"   Mean: {returns_summary.mean():.6f}")
        print(f"   Std: {returns_summary.std():.6f}")
        print(f"   Skew: {returns_summary.skew():.4f}")
        print(f"   Kurtosis: {returns_summary.kurtosis():.4f}")

    print("\n✅ Target variable analysis complete!")


if __name__ == "__main__":
    main()
