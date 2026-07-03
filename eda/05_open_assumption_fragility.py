"""
EDA Script 5: Open Price Assumption Fragility Analysis
======================================================
Analyze how fragile the assumption "I know the open price" is.

Key questions:
1. How much price volatility exists (proxy for execution risk)?
2. What happens if execution price differs from open (slippage)?
3. Under what conditions does this assumption break?
4. Does the strategy fall apart when it breaks?

Uses volatility as proxy for intraday range (no high/low data available).
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")


def load_data():
    """Load the processed dataset and merge with high/low from raw prices."""
    dataset_file = PROCESSED_DIR / "dataset_news_days.csv.gz"
    df = pd.read_csv(dataset_file, compression="gzip")
    print(f"Loaded {len(df):,} rows from processed dataset")

    # Load raw prices with high/low
    prices_file = RAW_DIR / "temp_prices_2021_2024_anon.tsv"
    if prices_file.exists():
        prices = pd.read_csv(prices_file, sep="\t")
        print(f"Loaded {len(prices):,} rows from raw prices (has high/low)")

        # Merge high/low into main dataset
        prices = prices[["date", "symbol", "high", "low"]].copy()
        prices["date"] = pd.to_datetime(prices["date"]).dt.strftime("%Y-%m-%d")

        df["trading_date_str"] = pd.to_datetime(
            df["trading_date"]
        ).dt.strftime("%Y-%m-%d")

        df = df.merge(
            prices,
            left_on=["trading_date_str", "symbol"],
            right_on=["date", "symbol"],
            how="left",
        )
        df = df.drop(columns=["date", "trading_date_str"], errors="ignore")

        has_hl = df["high"].notna().sum()
        print(f"Matched high/low for {has_hl:,} rows ({has_hl/len(df):.1%})")

    return df


def analyze_intraday_range(df):
    """Analyze actual intraday range using high/low data."""
    print("\n" + "=" * 70)
    print("INTRADAY PRICE MOVEMENT FROM OPEN")
    print("=" * 70)

    df = df.copy()

    # Calculate actual range metrics
    df["high_from_open"] = (df["high"] - df["open"]) / df["open"]
    df["low_from_open"] = (df["open"] - df["low"]) / df["open"]
    df["intraday_range"] = (df["high"] - df["low"]) / df["open"]

    print("\n📊 How far does price move from open? (as % of open price)")
    print("\n  Upside from Open (high - open):")
    print(f"    Mean:   {df['high_from_open'].mean():.2%}")
    print(f"    Median: {df['high_from_open'].median():.2%}")
    print(f"    90th:   {df['high_from_open'].quantile(0.90):.2%}")
    print(f"    95th:   {df['high_from_open'].quantile(0.95):.2%}")

    print("\n  Downside from Open (open - low):")
    print(f"    Mean:   {df['low_from_open'].mean():.2%}")
    print(f"    Median: {df['low_from_open'].median():.2%}")
    print(f"    90th:   {df['low_from_open'].quantile(0.90):.2%}")
    print(f"    95th:   {df['low_from_open'].quantile(0.95):.2%}")

    print("\n  Total Intraday Range (high - low):")
    print(f"    Mean:   {df['intraday_range'].mean():.2%}")
    print(f"    Median: {df['intraday_range'].median():.2%}")
    print(f"    90th:   {df['intraday_range'].quantile(0.90):.2%}")
    print(f"    95th:   {df['intraday_range'].quantile(0.95):.2%}")

    print("\n  💡 Key Insight:")
    print(
        f"     - Median range is "
        f"{df['intraday_range'].median():.2%} of open price"
    )
    print(
        f"     - If you miss the open, worst case slippage is ~"
        f"{df['intraday_range'].median()/2:.2%}"
    )
    print(
        f"     - On 10% of days, range exceeds "
        f"{df['intraday_range'].quantile(0.90):.2%}"
    )

    return df


def simulate_slippage_impact(
    df, slippage_bps_list=[0, 10, 25, 50, 100, 200, 500, 884, 1000]
):
    """Simulate how slippage affects SHORT strategy returns."""
    print("\n" + "=" * 70)
    print("SLIPPAGE IMPACT ON SHORT STRATEGY RETURNS")
    print("=" * 70)

    df = df.copy()
    results = []

    for slippage_bps in slippage_bps_list:
        slippage = slippage_bps / 10000
        # Short strategy: negative r_OC, minus slippage cost
        # If shorting and price gaps up, we lose more (worse entry)
        adjusted_return = -df["r_OC"] - slippage

        mean_return = adjusted_return.mean()
        total_return = adjusted_return.sum()
        sharpe = (
            adjusted_return.mean() / adjusted_return.std() * np.sqrt(252)
            if adjusted_return.std() > 0
            else 0
        )
        win_rate = (adjusted_return > 0).mean()

        results.append(
            {
                "slippage_bps": slippage_bps,
                "mean_return": mean_return,
                "total_return": total_return,
                "sharpe": sharpe,
                "win_rate": win_rate,
            }
        )

    results_df = pd.DataFrame(results)

    print("\n📈 Short Strategy Performance vs Slippage:")
    print("\n  Slippage | Mean Return |  Sharpe  | Win Rate | Total Return")
    print("  " + "-" * 60)
    for _, row in results_df.iterrows():
        color = (
            "🔴"
            if row["mean_return"] < 0
            else "🟢" if row["slippage_bps"] > 500 else "🟡"
        )
        print(
            f"  {color} {row['slippage_bps']:>3} bps |   "
            f"{row['mean_return']:>7.4f} | {row['sharpe']:>8.2f} |  "
            f"{row['win_rate']:>6.1%} |    "
            f"{row['total_return']:>7.2f}"
        )

    base_return = results_df[results_df["slippage_bps"] == 0][
        "mean_return"
    ].values[0]
    if base_return > 0:
        breakeven_bps = base_return * 10000
        print(f"\n  ✅ Breakeven slippage: ~{breakeven_bps:.0f} bps")
        print(
            f"      Strategy remains profitable up to "
            f"{breakeven_bps:.0f} bps slippage"
        )

        # Show cushion
        typical_slippage = 25  # bps for liquid stocks
        cushion = breakeven_bps - typical_slippage
        print(
            f"      Cushion vs typical slippage "
            f"({typical_slippage} bps): {cushion:.0f} bps"
        )
    else:
        print(
            f"\n  ❌ Base strategy has negative mean return ({base_return:.4f})"
        )

    return results_df


def analyze_gap_correlation_with_fragility(df):
    """Analyze: does larger gap = more fragile assumption?"""
    print("\n" + "=" * 70)
    print("GAP SIZE vs INTRADAY VOLATILITY (Fragility Analysis)")
    print("=" * 70)

    df = df.copy()
    df["abs_gap"] = df["r_CO"].abs()
    df["intraday_range"] = (df["high"] - df["low"]) / df["open"]
    df["gap_category"] = pd.cut(
        df["abs_gap"],
        bins=[0, 0.02, 0.05, 0.10, 1.0],
        labels=[
            "Small (<2%)",
            "Medium (2-5%)",
            "Large (5-10%)",
            "Extreme (>10%)",
        ],
    )

    df["gap_reversal"] = np.sign(df["r_CO"]) != np.sign(df["r_OC"])

    print("\n📊 Intraday Range by Gap Size:")
    print(
        "\n  Gap Category      | Count | Avg Range | "
        "Med Range | Gap Reversal %"
    )
    print("  " + "-" * 70)

    for cat in [
        "Small (<2%)",
        "Medium (2-5%)",
        "Large (5-10%)",
        "Extreme (>10%)",
    ]:
        subset = df[df["gap_category"] == cat]
        if len(subset) > 0:
            print(
                f"  {cat:<18} | {len(subset):>5} |   "
                f"{subset['intraday_range'].mean():>6.2%}  |   "
                f"{subset['intraday_range'].median():>6.2%}  |     "
                f"{subset['gap_reversal'].mean():>6.1%}"
            )

    print("\n  💡 Interpretation:")
    print(
        "     - Larger gaps = wider intraday ranges = "
        "harder to execute at open"
    )
    print(
        "     - Gap reversal % shows how often intraday move opposes the gap"
    )
    print("     - High reversal = gap overshoot, market corrects intraday")

    return df


def analyze_worst_case_scenarios(df):
    """Identify specific scenarios where the open assumption breaks badly."""
    print("\n" + "=" * 70)
    print("WORST-CASE SCENARIOS (When Assumption Breaks)")
    print("=" * 70)

    df = df.copy()
    df["worst_long_slippage"] = (df["open"] - df["low"]) / df["open"]
    df["worst_short_slippage"] = (df["high"] - df["open"]) / df["open"]

    print("\n📊 Worst-Case Slippage (if you miss the open entirely):")
    print("\n  If going LONG and price drops to low:")
    print(f"    Mean worst case:   {df['worst_long_slippage'].mean():>6.2%}")
    print(f"    Median:            {df['worst_long_slippage'].median():>6.2%}")
    print(
        f"    90th percentile:   "
        f"{df['worst_long_slippage'].quantile(0.90):>6.2%}"
    )
    print(
        f"    95th percentile:   "
        f"{df['worst_long_slippage'].quantile(0.95):>6.2%}"
    )

    print("\n  If going SHORT and price rips to high:")
    print(f"    Mean worst case:   {df['worst_short_slippage'].mean():>6.2%}")
    print(
        f"    Median:            "
        f"{df['worst_short_slippage'].median():>6.2%}"
    )
    print(
        f"    90th percentile:   "
        f"{df['worst_short_slippage'].quantile(0.90):>6.2%}"
    )
    print(
        f"    95th percentile:   "
        f"{df['worst_short_slippage'].quantile(0.95):>6.2%}"
    )

    print("\n📋 Top 10 Worst Days for 'Know the Open' Assumption:")
    df["max_intraday_move"] = df[
        ["worst_long_slippage", "worst_short_slippage"]
    ].max(axis=1)
    worst_days = df.nlargest(10, "max_intraday_move")[
        [
            "trading_date",
            "symbol",
            "r_CO",
            "r_OC",
            "max_intraday_move",
            "open",
            "high",
            "low",
            "close",
        ]
    ]
    print(
        "\n  Date       | Symbol |   Gap   | r_OC   | "
        "Max Move | Open→High→Low→Close"
    )
    print("  " + "-" * 75)
    for _, row in worst_days.iterrows():
        print(
            f"  {str(row['trading_date'])[:10]} | "
            f"{row['symbol']:<6} | {row['r_CO']:>6.1%} | "
            f"{row['r_OC']:>6.1%} |  "
            f"{row['max_intraday_move']:>6.1%}  | "
            f"{row['open']:.1f}→{row['high']:.1f}→"
            f"{row['low']:.1f}→{row['close']:.1f}"
        )

    return df


def simulate_execution_windows(df):
    """Simulate execution at different points for SHORT strategy."""
    print("\n" + "=" * 70)
    print("EXECUTION WINDOW SENSITIVITY (SHORT STRATEGY)")
    print("=" * 70)

    df = df.copy()
    df["intraday_range"] = (df["high"] - df["low"]) / df["open"]

    print("\n📊 If you execute at various points after open (SHORT):")
    print(
        "   (Assuming adverse execution - you lose some % of the day's range)"
    )
    print(
        "\n  Execution Point    | Avg Added Cost | "
        "Short Return | Still Viable?"
    )
    print("  " + "-" * 65)

    base_short_return = -df["r_OC"].mean()  # Short strategy base return

    for pct in [0, 10, 25, 50]:
        adverse_cost = df["intraday_range"] * (pct / 100)
        # Short return minus execution cost
        adjusted_return = -df["r_OC"] - adverse_cost
        new_mean = adjusted_return.mean()
        viable = "✅ Yes" if new_mean > 0 else "❌ No"
        print(
            f"  {pct:>3}% of range       |      "
            f"{adverse_cost.mean():>6.2%}      |   "
            f"{new_mean:>6.2%}   | {viable}"
        )

    # Calculate breakeven for shorts
    if base_short_return > 0:
        avg_range = df["intraday_range"].mean()
        breakeven_pct = (base_short_return / avg_range) * 100
        print(f"\n  ✅ Short breakeven: {breakeven_pct:.1f}% of daily range")
        print(
            f"      Strategy tolerates up to {breakeven_pct:.1f}% range loss"
        )

        # Show how much cushion
        typical_execution_loss = 0.02  # 2% of range for decent execution
        cushion_pct = breakeven_pct - typical_execution_loss
        print(
            f"      Cushion vs typical execution "
            f"({typical_execution_loss*100:.0f}%): {cushion_pct:.1f}%"
        )

    return df


def create_fragility_visualization(df):
    """Create visualization of assumption fragility."""
    df = df.copy()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Distribution of intraday range
    ax1 = axes[0, 0]
    intraday_range = ((df["high"] - df["low"]) / df["open"] * 100).clip(0, 30)
    ax1.hist(
        intraday_range,
        bins=50,
        edgecolor="black",
        alpha=0.7,
        color="steelblue",
    )
    ax1.axvline(
        intraday_range.median(),
        color="red",
        linestyle="--",
        label=f"Median: {intraday_range.median():.1f}%",
    )
    ax1.axvline(
        intraday_range.quantile(0.90),
        color="orange",
        linestyle="--",
        label=f"90th: {intraday_range.quantile(0.90):.1f}%",
    )
    ax1.set_xlabel("Intraday Range (% of Open)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Intraday Price Range Distribution")
    ax1.legend()

    # 2. Gap size vs Intraday range
    ax2 = axes[0, 1]
    abs_gap = (df["r_CO"].abs() * 100).clip(0, 20)
    intraday = ((df["high"] - df["low"]) / df["open"] * 100).clip(0, 30)
    ax2.scatter(abs_gap, intraday, alpha=0.5, s=20)
    ax2.set_xlabel("Absolute Gap Size (%)")
    ax2.set_ylabel("Intraday Range (%)")
    ax2.set_title("Gap Size vs Intraday Volatility")
    z = np.polyfit(abs_gap, intraday, 1)
    p = np.poly1d(z)
    ax2.plot(sorted(abs_gap), p(sorted(abs_gap)), "r--", alpha=0.8)

    # 3. Slippage impact on SHORT returns
    ax3 = axes[1, 0]
    slippage_levels = [0, 25, 50, 75, 100, 150, 200, 500, 884, 1000]
    short_returns = [-df["r_OC"].mean() - s / 10000 for s in slippage_levels]
    colors = ["green" if r > 0 else "red" for r in short_returns]
    ax3.bar(
        [str(s) for s in slippage_levels],
        [r * 100 for r in short_returns],
        color=colors,
        edgecolor="black",
    )
    ax3.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax3.set_xlabel("Slippage (bps)")
    ax3.set_ylabel("Mean Return (%)")
    ax3.set_title("SHORT Strategy Mean Return vs Slippage")

    # 4. CDF of worst-case slippage
    ax4 = axes[1, 1]
    worst_case = ((df["high"] - df["low"]) / df["open"] * 100).sort_values()
    cdf = np.arange(1, len(worst_case) + 1) / len(worst_case)
    ax4.plot(worst_case, cdf, linewidth=2)
    ax4.axhline(0.5, color="gray", linestyle=":", alpha=0.7)
    ax4.axhline(0.9, color="gray", linestyle=":", alpha=0.7)
    ax4.set_xlabel("Intraday Range (%)")
    ax4.set_ylabel("Cumulative Probability")
    ax4.set_title("CDF of Intraday Range (Execution Risk)")
    ax4.set_xlim(0, 30)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "open_assumption_fragility.png",
        dpi=150,
        bbox_inches="tight",
    )
    print(
        f"\n📊 Saved visualization to "
        f"{OUTPUT_DIR / 'open_assumption_fragility.png'}"
    )
    plt.close()


def validity_assessment(df):
    """Final assessment: is the open price assumption valid?"""
    print("\n" + "=" * 70)
    print("VALIDITY ASSESSMENT: 'I KNOW THE OPEN PRICE'")
    print("=" * 70)

    df = df.copy()
    df["intraday_range"] = (df["high"] - df["low"]) / df["open"]

    median_range = df["intraday_range"].median()
    p90_range = df["intraday_range"].quantile(0.90)
    mean_r_oc = df["r_OC"].mean()
    # For SHORT strategy, tolerance is based on negative r_OC
    short_mean = -mean_r_oc
    tolerance_bps = short_mean * 10000 if short_mean > 0 else 0

    print(
        f"""
    ┌─────────────────────────────────────────────────────────────────────┐
    │                    OPEN PRICE ASSUMPTION VALIDITY                   │
    ├─────────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │  KEY METRICS:                                                       │
    """
        f"    │    • Median intraday range:     "
        f"{median_range:>6.2%}                          │\n"
        f"    │    • 90th percentile range:     "
        f"{p90_range:>6.2%}                          │\n"
        f"    │    • Base r_OC mean:             "
        f"{mean_r_oc:>7.4f} "
        f"({mean_r_oc*100:>5.2f}%)                 │\n"
        f"    │    • SHORT strategy mean:        "
        f"{short_mean:>7.4f} "
        f"({short_mean*100:>5.2f}%)                 │\n"
        f"    │    • Slippage tolerance (short): "
        f"{tolerance_bps:>6.0f} bps                          │\n"
        f"    │"
        "                                                                     "
        "│\n"
        "    ├──────────────────────────────────"
        "─────────────────────────────────────┤\n"
        "    │  VALIDITY CONDITIONS:             "
        "                                    │\n"
        "    │                                  "
        "                                     │"
    )

    conditions_met = 0

    if tolerance_bps > 500:
        print(
            f"    │    ✅ Slippage tolerance "
            f"({tolerance_bps:.0f} bps) is EXCELLENT              │"
        )
        conditions_met += 1
    elif tolerance_bps > 100:
        print(
            f"    │    ✅ Slippage tolerance "
            f"({tolerance_bps:.0f} bps) is very good               │"
        )
        conditions_met += 1
    elif tolerance_bps > 50:
        print(
            f"    │    ✅ Slippage tolerance "
            f"({tolerance_bps:.0f} bps) is reasonable             │"
        )
        conditions_met += 1
    else:
        print(
            f"    │    ❌ Slippage tolerance "
            f"({tolerance_bps:.0f} bps) is too thin                │"
        )

    print(
        "    │"
        "                                   "
        "                                  │"
    )

    if median_range < 0.05:
        print(
            f"    │    ✅ Median range "
            f"({median_range:.2%}) suggests stable opens                 │"
        )
        conditions_met += 1
    elif median_range < 0.10:
        print(
            f"    │    ⚠️  Median range "
            f"({median_range:.2%}) indicates moderate volatility        │"
        )
        conditions_met += 0.5
    else:
        print(
            f"    │    ❌ Median range "
            f"({median_range:.2%}) indicates high volatility             │"
        )

    print(
        "    │"
        "                                   "
        "                                  │"
    )

    if p90_range < 0.15:
        print(
            f"    │    ✅ 90th pct range "
            f"({p90_range:.2%}) is manageable                        │"
        )
        conditions_met += 1
    elif p90_range < 0.25:
        print(
            f"    │    ⚠️  90th pct range "
            f"({p90_range:.2%}) shows some tail risk                │"
        )
        conditions_met += 0.5
    else:
        print(
            f"    │    ❌ 90th pct range "
            f"({p90_range:.2%}) shows significant tail risk          │"
        )

    print(
        "    │"
        "                                   "
        "                                  │\n"
        "    ├──────────────────────────────────"
        "─────────────────────────────────────┤\n"
        "    │"
        "                                   "
        "                                  │"
    )

    if conditions_met >= 2.5:
        print(
            "    │  VERDICT: ✅ ASSUMPTION IS ROBUST "
            "FOR SHORTS                        │\n"
            "    │"
            "                                   "
            "                                  │\n"
            '    │  The "know the open price" '
            "assumption is very robust for shorts.   │\n"
            "    │  Massive slippage tolerance "
            "allows flexible execution options.      │"
        )
        validity = "ROBUST"
    elif conditions_met >= 1.5:
        print(
            "    │  VERDICT: ✅ ASSUMPTION IS VALID "
            "FOR SHORTS                         │\n"
            "    │"
            "                                   "
            "                                  │\n"
            "    │  The assumption holds well "
            "for short strategy.                     │\n"
            "    │  Standard execution methods "
            "should work fine.                      │"
        )
        validity = "VALID"
    else:
        print(
            "    │  VERDICT: ⚠️  ASSUMPTION IS "
            "CONDITIONAL FOR SHORTS                    │\n"
            "    │"
            "                                   "
            "                                  │\n"
            "    │  Need careful execution or "
            "reduce position size.                   │\n"
            "    │  Consider market-on-open "
            "orders.                                    │"
        )
        validity = "CONDITIONAL"

    print(
        "    │"
        "                                   "
        "                                  │\n"
        "    └──────────────────────────────────"
        "─────────────────────────────────────┘\n"
        "    "
    )

    print("\n  📋 PRACTICAL RECOMMENDATIONS (SHORT STRATEGY):")
    print("\n  1. EXECUTION METHOD:")
    print("     • Market-on-Open (MOO) orders - excellent for shorts")
    print("     • Limit orders at open price - high fill rate expected")
    print("     • First 5-minute VWAP - minimal impact on returns")

    print("\n  2. WHEN TO BE CAUTIOUS:")
    print("     • Extreme gap-up days (>10%) - potential short squeeze risk")
    print("     • Hard-to-borrow stocks - locate issues, not execution")
    print("     • High borrow costs - check before shorting")

    print("\n  3. POSITION SIZING (SHORTS):")
    print("     • Gap < 2%:   Full position (high confidence)")
    print("     • Gap 2-5%:   75% position")
    print("     • Gap 5-10%:  50% position (higher reversal risk)")
    print("     • Gap > 10%:  25% position or skip (squeeze risk)")

    print("\n  4. RISK MANAGEMENT:")
    print("     • Stop-loss: 15% above entry (protect against short squeezes)")
    print("     • Borrow availability: Check locate before execution")
    print("     • Cost monitoring: Track borrow costs vs returns")

    return validity


def main():
    print("=" * 70)
    print("OPEN PRICE ASSUMPTION FRAGILITY ANALYSIS")
    print("=" * 70)

    df = load_data()

    # Check required columns
    required = ["open", "close", "r_CO", "r_OC"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Check for high/low (may be merged from raw data)
    if "high" not in df.columns or "low" not in df.columns:
        raise ValueError("high/low columns not found. Check raw prices merge.")

    # Filter to rows with valid high/low
    df = df[df["high"].notna() & df["low"].notna()].copy()
    print(f"\nAnalyzing {len(df):,} rows with complete OHLC data")

    df = analyze_intraday_range(df)
    simulate_slippage_impact(df)
    df = analyze_gap_correlation_with_fragility(df)
    df = analyze_worst_case_scenarios(df)
    df = simulate_execution_windows(df)
    create_fragility_visualization(df)
    validity = validity_assessment(df)

    print("\n✅ Analysis complete!")
    return validity


if __name__ == "__main__":
    validity = main()
