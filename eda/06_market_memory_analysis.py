"""
EDA Script 6: Market Memory & News Propagation Analysis
=======================================================
Analyzes market memory through probability basics and Hurst exponent to
understand:
- Mean, standard deviation, skewness, kurtosis of returns
- Hurst exponent for memory detection (>0.55 memory, <0.45 no memory,
  0.45-0.55 noise)
- News accumulation and propagation into stock prices
- Information replication patterns over multiple days

Goal: Understand disorder, memory effects, and news-to-price transmission
dynamics
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# Setup
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def calculate_hurst_exponent(ts):
    """
    Calculate Hurst exponent for time series.

    H > 0.5: Persistent (trending) - memory exists
    H = 0.5: Random walk - no memory
    H < 0.5: Anti-persistent - mean-reverting
    """

    def hurst_func(H, lags):
        return H * np.log(lags) + np.log(0.5)

    # Create lags
    lags = range(2, min(100, len(ts) // 2))

    # Calculate R/S analysis
    rs_values = []
    for lag in lags:
        # Split into chunks
        n_chunks = len(ts) // lag
        if n_chunks < 2:
            continue

        chunks = np.array_split(ts[: n_chunks * lag], n_chunks)
        rs_chunk = []

        for chunk in chunks:
            if len(chunk) < 2:
                continue
            # Detrend
            mean_chunk = np.mean(chunk)
            deviate = chunk - mean_chunk

            # Cumulative deviation
            cumdev = np.cumsum(deviate)

            # Range
            R = np.max(cumdev) - np.min(cumdev)

            # Standard deviation
            S = np.std(chunk)

            if S > 0:
                rs_chunk.append(R / S)

        if rs_chunk:
            rs_values.append(np.mean(rs_chunk))

    if len(rs_values) < 5:
        return 0.5  # Default to random walk

    # Fit linear regression in log-log space
    lags_array = np.array(list(lags)[: len(rs_values)])
    rs_array = np.array(rs_values)

    try:
        # Linear regression on log(R/S) vs log(lag)
        log_lags = np.log(lags_array)
        log_rs = np.log(rs_array)

        H, _ = np.polyfit(log_lags, log_rs, 1)
        return H
    except Exception:
        return 0.5


def clean_price_data(df):
    """
    Clean price data following quant best practices.
    Removes outliers, invalid prices, and calculates robust returns.
    """
    print("🧹 Cleaning price data...")

    original_rows = len(df)

    # 1. Remove non-positive prices
    price_cols = ["open", "high", "low", "close"]
    for col in price_cols:
        if col in df.columns:
            df = df[df[col] > 0]

    # 2. Validate price relationships
    if all(col in df.columns for col in ["high", "low", "open", "close"]):
        # High should be >= Low
        df = df[df["high"] >= df["low"]]

        # High should be >= max(open, close)
        df = df[df["high"] >= df[["open", "close"]].max(axis=1)]

        # Low should be <= min(open, close)
        df = df[df["low"] <= df[["open", "close"]].min(axis=1)]

    # 3. Calculate returns with safeguards
    df["r_intraday"] = (df["close"] - df["open"]) / df["open"]

    # 4. Remove extreme outliers (winsorize at 1%/99%)
    lower_bound = df["r_intraday"].quantile(0.01)
    upper_bound = df["r_intraday"].quantile(0.99)

    # Also filter out impossible returns (> |100%|)
    extreme_filter = (
        (df["r_intraday"].abs() <= 1.0)
        & (df["r_intraday"] >= lower_bound)
        & (df["r_intraday"] <= upper_bound)
    )

    df = df[extreme_filter]

    cleaned_rows = len(df)
    removal_rate = 100 * (original_rows - cleaned_rows) / original_rows

    print(
        f"   Removed {original_rows - cleaned_rows:,} rows "
        f"({removal_rate:.1f}%)"
    )
    print(
        f"   Return range: "
        f"[{df['r_intraday'].min():.4f}, {df['r_intraday'].max():.4f}]"
    )

    return df


def probability_basic_analysis(df, return_col=None):
    """
    Calculate basic probability statistics for returns.
    """
    print("=" * 60)
    print("PROBABILITY BASICS ANALYSIS")
    print("=" * 60)

    # Calculate returns if not provided
    if return_col not in df.columns:
        df = df.sort_values(["symbol", "date"])
        df["r_intraday"] = (df["close"] - df["open"]) / df["open"]
        return_col = "r_intraday"

    returns = df[return_col].dropna()

    print(f"\n📊 Basic Statistics for {return_col}:")
    print(f"   Count: {len(returns):,}")
    print(f"   Mean: {returns.mean():.6f}")
    print(f"   Std Dev: {returns.std():.6f}")
    print(f"   Variance: {returns.var():.6f}")

    print("\n📐 Higher Order Moments:")
    print(f"   Skewness: {returns.skew():.4f}")
    print(f"   Kurtosis: {returns.kurtosis():.4f}")
    print(f"   Excess Kurtosis: {returns.kurtosis():.4f}")

    # Distribution characteristics
    print("\n📈 Distribution Characteristics:")
    print(f"   Min: {returns.min():.4f}")
    print(f"   Max: {returns.max():.4f}")
    print(f"   Median: {returns.median():.6f}")

    # Percentiles
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    print("\n📊 Key Percentiles:")
    for p in percentiles:
        print(f"   {p}th: {returns.quantile(p/100):.4f}")

    # Tail analysis
    lower_tail = (returns < returns.quantile(0.05)).sum()
    upper_tail = (returns > returns.quantile(0.95)).sum()
    print("\n🔍 Tail Analysis:")
    print(f"   Lower 5% tail: {lower_tail:,} observations")
    print(f"   Upper 5% tail: {upper_tail:,} observations")
    print(f"   Tail ratio: {upper_tail/lower_tail:.2f}")

    return returns


def hurst_memory_analysis(df, return_col=None):
    """
    Analyze market memory using Hurst exponent.
    """
    print("\n" + "=" * 60)
    print("HURST EXPONENT - MARKET MEMORY ANALYSIS")
    print("=" * 60)

    # Calculate returns if not provided
    if return_col not in df.columns:
        df = df.sort_values(["symbol", "date"])
        df["r_intraday"] = (df["close"] - df["open"]) / df["open"]
        return_col = "r_intraday"

    # Overall Hurst exponent
    returns = df[return_col].dropna()
    if len(returns) < 100:
        print("⚠️  Insufficient data for Hurst analysis")
        return None

    overall_hurst = calculate_hurst_exponent(returns.values)

    print("\n🧠 Overall Market Memory:")
    print(f"   Hurst Exponent: {overall_hurst:.4f}")

    if overall_hurst > 0.55:
        memory_type = "STRONG MEMORY (Persistent)"
        interpretation = "Trending behavior - past influences future"
    elif overall_hurst < 0.45:
        memory_type = "ANTI-MEMORY (Mean-reverting)"
        interpretation = "Reverting behavior - extremes correct themselves"
    else:
        memory_type = "NO MEMORY (Random Walk)"
        interpretation = "Pure noise - no predictable patterns"

    print(f"   Type: {memory_type}")
    print(f"   Interpretation: {interpretation}")

    # Symbol-wise Hurst analysis
    symbol_hurst = {}
    for symbol in df["symbol"].unique():
        symbol_returns = df[df["symbol"] == symbol][return_col].dropna()
        if len(symbol_returns) >= 50:
            h = calculate_hurst_exponent(symbol_returns.values)
            symbol_hurst[symbol] = h

    if symbol_hurst:
        hurst_values = list(symbol_hurst.values())
        print("\n📈 Symbol-wise Memory Distribution:")
        print(f"   Mean Hurst: {np.mean(hurst_values):.4f}")
        print(f"   Std Hurst: {np.std(hurst_values):.4f}")
        print(f"   Min Hurst: {np.min(hurst_values):.4f}")
        print(f"   Max Hurst: {np.max(hurst_values):.4f}")

        # Categorize symbols
        memory_symbols = sum(1 for h in hurst_values if h > 0.55)
        anti_memory_symbols = sum(1 for h in hurst_values if h < 0.45)
        noise_symbols = (
            len(hurst_values) - memory_symbols - anti_memory_symbols
        )

        print("\n🏷️  Symbol Categories:")
        print(
            f"   Memory (>0.55): {memory_symbols} "
            f"({100*memory_symbols/len(hurst_values):.1f}%)"
        )
        print(
            f"   Anti-memory (<0.45): {anti_memory_symbols} "
            f"({100*anti_memory_symbols/len(hurst_values):.1f}%)"
        )
        print(
            f"   Noise (0.45-0.55): {noise_symbols} "
            f"({100*noise_symbols/len(hurst_values):.1f}%)"
        )

    return overall_hurst, symbol_hurst


def news_accumulation_analysis(news_df, price_df):
    """
    Analyze how news accumulates and propagates to stock prices.
    """
    print("\n" + "=" * 60)
    print("NEWS ACCUMULATION & PROPAGATION ANALYSIS")
    print("=" * 60)

    # Merge news and price data
    news_df["date"] = pd.to_datetime(news_df["timestamp"]).dt.date
    price_df["date"] = pd.to_datetime(price_df["date"]).dt.date

    # Daily news counts per symbol
    daily_news = (
        news_df.groupby(["symbol", "date"])
        .size()
        .reset_index(name="news_count")
    )

    # Merge with price data
    merged = price_df.merge(daily_news, on=["symbol", "date"], how="left")
    merged["news_count"] = merged["news_count"].fillna(0)

    print("\n📰 News Accumulation Patterns:")
    print(f"   Days with news: {(merged['news_count'] > 0).sum():,}")
    print(f"   Days without news: {(merged['news_count'] == 0).sum():,}")
    print(
        f"   Avg news per trading day: " f"{merged['news_count'].mean():.2f}"
    )
    print(f"   Max news in one day: {merged['news_count'].max()}")

    # Calculate returns
    merged["r_intraday"] = (merged["close"] - merged["open"]) / merged["open"]

    news_days = merged[merged["news_count"] > 0]["r_intraday"].dropna()
    no_news_days = merged[merged["news_count"] == 0]["r_intraday"].dropna()

    print("\n📈 News Impact on Returns:")
    print(
        f"   News days return: {news_days.mean():.6f} ± {news_days.std():.6f}"
    )
    print(
        f"   No news days return: {no_news_days.mean():.6f} "
        f"± {no_news_days.std():.6f}"
    )
    print(f"   Difference: {news_days.mean() - no_news_days.mean():.6f}")

    # News intensity analysis
    high_news = merged[merged["news_count"] >= 3]["r_intraday"].dropna()
    medium_news = merged[
        (merged["news_count"] >= 1) & (merged["news_count"] < 3)
    ]["r_intraday"].dropna()

    if len(high_news) > 0:
        print("\n🔥 News Intensity Impact:")
        print(
            f"   High news (≥3 items): {high_news.mean():.6f} "
            f"± {high_news.std():.6f}"
        )
        print(
            f"   Medium news (1-2 items): {medium_news.mean():.6f} "
            f"± {medium_news.std():.6f}"
        )

    return merged


def information_replication_analysis(merged_df):
    """
    Analyze how information replicates over multiple days.
    """
    print("\n" + "=" * 60)
    print("INFORMATION REPLICATION ANALYSIS")
    print("=" * 60)

    # Sort by symbol and date
    merged_df = merged_df.sort_values(["symbol", "date"])

    # Calculate lagged returns and news
    merged_df["r_prev"] = merged_df.groupby("symbol")["r_intraday"].shift(1)
    merged_df["news_prev"] = merged_df.groupby("symbol")["news_count"].shift(1)

    # Autocorrelation analysis
    clean_data = merged_df.dropna(subset=["r_intraday", "r_prev"])

    print("\n🔄 Return Autocorrelation:")
    autocorr = clean_data["r_intraday"].autocorr(lag=1)
    print(f"   1-day lag: {autocorr:.4f}")

    # News persistence
    news_autocorr = clean_data["news_count"].autocorr(lag=1)
    print("\n📰 News Persistence:")
    print(f"   1-day news autocorr: {news_autocorr:.4f}")

    # Cross-correlation: previous news -> current returns
    cross_corr = clean_data["news_prev"].corr(clean_data["r_intraday"])
    print("\n🔗 News-to-Return Transmission:")
    print(f"   Previous news → Current return: {cross_corr:.4f}")

    # Multi-day analysis
    print("\n📅 Multi-day Information Decay:")
    for lag in range(1, 6):
        if lag < len(clean_data):
            lagged_corr = clean_data["r_intraday"].autocorr(lag=lag)
            print(f"   {lag}-day return autocorr: {lagged_corr:.4f}")

    # Volatility clustering
    clean_data["abs_return"] = clean_data["r_intraday"].abs()
    vol_autocorr = clean_data["abs_return"].autocorr(lag=1)
    print("\n📊 Volatility Clustering:")
    print(f"   |Return| autocorr: {vol_autocorr:.4f}")

    return clean_data


def create_memory_visualizations(returns, hurst_data, merged_df):
    """
    Create comprehensive visualizations for market memory analysis.
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))

    # 1. Return distribution with moments
    ax1 = axes[0, 0]
    clipped_returns = returns.clip(-0.1, 0.1)
    ax1.hist(
        clipped_returns, bins=100, edgecolor="black", alpha=0.7, density=True
    )

    # Overlay normal distribution
    x_range = np.linspace(-0.1, 0.1, 100)
    normal_dist = stats.norm.pdf(x_range, returns.mean(), returns.std())
    ax1.plot(x_range, normal_dist, "r-", linewidth=2, label="Normal")

    ax1.set_title(
        f"Return Distribution\n"
        f"(Skew={returns.skew():.2f}, "
        f"Kurt={returns.kurtosis():.2f})"
    )
    ax1.set_xlabel("Return")
    ax1.set_ylabel("Density")
    ax1.legend()

    # 2. Hurst exponent distribution
    ax2 = axes[0, 1]
    if hurst_data and len(hurst_data) > 1:
        hurst_values = list(hurst_data.values())
        ax2.hist(hurst_values, bins=20, edgecolor="black", alpha=0.7)
        ax2.axvline(
            x=0.55, color="red", linestyle="--", label="Memory threshold"
        )
        ax2.axvline(
            x=0.45,
            color="orange",
            linestyle="--",
            label="Anti-memory threshold",
        )
        ax2.axvline(x=0.5, color="gray", linestyle=":", label="Random walk")
        ax2.set_title("Symbol-wise Hurst Exponent Distribution")
        ax2.set_xlabel("Hurst Exponent")
        ax2.set_ylabel("Count")
        ax2.legend()

    # 3. News impact on returns
    ax3 = axes[1, 0]
    news_returns = merged_df[merged_df["news_count"] > 0]["r_intraday"]
    no_news_returns = merged_df[merged_df["news_count"] == 0]["r_intraday"]

    ax3.hist(
        [news_returns.clip(-0.05, 0.05), no_news_returns.clip(-0.05, 0.05)],
        bins=50,
        alpha=0.7,
        label=["News days", "No news days"],
        edgecolor="black",
    )
    ax3.set_title("Return Distribution: News vs No News Days")
    ax3.set_xlabel("Return")
    ax3.set_ylabel("Count")
    ax3.legend()

    # 4. Autocorrelation structure
    ax4 = axes[1, 1]
    max_lags = min(20, len(returns) // 4)
    lags = range(1, max_lags + 1)
    autocorrs = [returns.autocorr(lag=lag) for lag in lags]

    ax4.plot(lags, autocorrs, "bo-", markersize=4)
    ax4.axhline(y=0, color="red", linestyle="--", alpha=0.5)
    ax4.axhline(y=0.05, color="gray", linestyle=":", alpha=0.5)
    ax4.axhline(y=-0.05, color="gray", linestyle=":", alpha=0.5)
    ax4.set_title("Return Autocorrelation Function")
    ax4.set_xlabel("Lag (days)")
    ax4.set_ylabel("Autocorrelation")
    ax4.grid(True, alpha=0.3)

    # 5. News intensity vs return magnitude
    ax5 = axes[2, 0]
    news_intensity = merged_df.groupby("news_count")["r_intraday"].agg(
        ["mean", "count"]
    )
    news_intensity = news_intensity[
        news_intensity["count"] >= 10
    ]  # Filter for significance

    if len(news_intensity) > 0:
        ax5.bar(
            news_intensity.index,
            news_intensity["mean"],
            edgecolor="black",
            alpha=0.7,
        )
        ax5.set_title("Average Return by News Intensity")
        ax5.set_xlabel("Number of News Items")
        ax5.set_ylabel("Average Return")
        ax5.grid(True, alpha=0.3)

    # 6. Volatility clustering
    ax6 = axes[2, 1]
    abs_returns = returns.abs()
    vol_lags = range(1, min(20, len(abs_returns) // 4))
    vol_autocorrs = [abs_returns.autocorr(lag=lag) for lag in vol_lags]

    ax6.plot(vol_lags, vol_autocorrs, "ro-", markersize=4)
    ax6.axhline(y=0, color="red", linestyle="--", alpha=0.5)
    ax6.set_title("Volatility Clustering (|Return| Autocorrelation)")
    ax6.set_xlabel("Lag (days)")
    ax6.set_ylabel("|Return| Autocorrelation")
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "market_memory_analysis.png", dpi=150, bbox_inches="tight"
    )
    print(
        f"\n📊 Saved visualization to "
        f"{OUTPUT_DIR / 'market_memory_analysis.png'}"
    )
    plt.close()


def main():
    print("Loading data for market memory analysis...")

    # Load price data
    price_file = RAW_DIR / "temp_prices_2021_2024_anon.tsv"
    if not price_file.exists():
        print("❌ Price data not found")
        return

    price_df = pd.read_csv(price_file, sep="\t", parse_dates=["date"])

    # Load news data
    news_files = sorted(RAW_DIR.glob("temp_offerings_*.tsv"))
    if not news_files:
        print("❌ News data not found")
        return

    news_dfs = []
    for f in news_files:
        df = pd.read_csv(f, sep="\t", parse_dates=["timestamp"])
        news_dfs.append(df)
    news_df = pd.concat(news_dfs, ignore_index=True)

    print(
        f"✅ Loaded {len(price_df):,} price records and "
        f"{len(news_df):,} news items"
    )

    # Clean price data first!
    price_df = clean_price_data(price_df)

    # Probability basics analysis
    returns = probability_basic_analysis(price_df)

    # Hurst exponent analysis
    hurst_results = hurst_memory_analysis(price_df)
    overall_hurst, symbol_hurst = (
        hurst_results if hurst_results else (None, None)
    )

    # News accumulation analysis
    merged_df = news_accumulation_analysis(news_df, price_df)

    # Information replication analysis
    analysis_df = information_replication_analysis(merged_df)

    # Create visualizations
    print("\nCreating visualizations...")
    create_memory_visualizations(returns, symbol_hurst, analysis_df)

    # Summary
    print("\n" + "=" * 60)
    print("MARKET MEMORY SUMMARY")
    print("=" * 60)

    if overall_hurst:
        print("\n🧠 Overall Market Memory:")
        print(f"   Hurst Exponent: {overall_hurst:.4f}")

        if overall_hurst > 0.55:
            memory_type = "Persistent (Memory)"
        elif overall_hurst < 0.45:
            memory_type = "Anti-persistent (Mean-reverting)"
        else:
            memory_type = "Random Walk (No memory)"

        print(f"   Type: {memory_type}")

    # Key metrics
    if analysis_df is not None:
        news_return_corr = analysis_df["news_prev"].corr(
            analysis_df["r_intraday"]
        )
        vol_clustering = analysis_df["abs_return"].autocorr(lag=1)

        print("\n📰 News Impact Metrics:")
        print(f"   News-to-return correlation: {news_return_corr:.4f}")
        print(f"   Volatility clustering: {vol_clustering:.4f}")

    print("\n✅ Market memory analysis complete!")


if __name__ == "__main__":
    main()
