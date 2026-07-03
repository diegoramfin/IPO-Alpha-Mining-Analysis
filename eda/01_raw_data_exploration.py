"""
EDA Script 1: Raw Data Exploration
==================================
Explores the raw data in data/raw to understand:
- Data structure and volume
- Temporal coverage
- Symbol distribution
- Text characteristics
- Price data patterns

Goal: Inform model selection decisions
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Setup
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def load_offerings_data():
    """Load all offerings TSV files."""
    files = sorted(RAW_DIR.glob("temp_offerings_*.tsv"))
    dfs = []
    for f in files:
        df = pd.read_csv(f, sep="\t", parse_dates=["timestamp"])
        df["source_file"] = f.name
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def load_prices_data():
    """Load price data."""
    price_file = RAW_DIR / "temp_prices_2021_2024_anon.tsv"
    return pd.read_csv(price_file, sep="\t", parse_dates=["date"])


def analyze_offerings(df):
    """Analyze offerings/news data."""
    print("=" * 60)
    print("OFFERINGS DATA ANALYSIS")
    print("=" * 60)

    print(f"\n📊 Shape: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"📅 Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"🏷️  Unique symbols: {df['symbol'].nunique():,}")

    # Yearly distribution
    df["year"] = df["timestamp"].dt.year
    yearly = df.groupby("year").size()
    print("\n📆 Yearly distribution:")
    for year, count in yearly.items():
        print(f"   {year}: {count:,} news items")

    # Headlines per symbol
    headlines_per_symbol = df.groupby("symbol").size()
    print("\n📰 Headlines per symbol:")
    print(f"   Mean: {headlines_per_symbol.mean():.2f}")
    print(f"   Median: {headlines_per_symbol.median():.0f}")
    print(f"   Max: {headlines_per_symbol.max()}")
    print(f"   Symbols with 1 headline: {(headlines_per_symbol == 1).sum()}")

    # Text length analysis
    df["headline_len"] = df["headline"].str.len()
    df["body_len"] = df["body"].str.len()
    print("\n📝 Text lengths:")
    print(
        "   Headline: "
        f"{df['headline_len'].mean():.0f} chars avg "
        f"(range: {df['headline_len'].min()}-"
        f"{df['headline_len'].max()})"
    )
    print(f"   Body: {df['body_len'].mean():.0f} chars avg")

    # Time of day analysis
    df["hour"] = df["timestamp"].dt.hour
    print("\n⏰ Time of day distribution:")
    pre_market = df[(df["hour"] >= 4) & (df["hour"] < 9.5)].shape[0]
    market_hours = df[(df["hour"] >= 9.5) & (df["hour"] < 16)].shape[0]
    after_hours = df[(df["hour"] >= 16) | (df["hour"] < 4)].shape[0]
    print(
        f"   Pre-market (4-9:30): {pre_market:,} "
        f"({100*pre_market/len(df):.1f}%)"
    )
    print(
        f"   Market hours (9:30-16): {market_hours:,} "
        f"({100*market_hours/len(df):.1f}%)"
    )
    print(
        f"   After hours: {after_hours:,} " f"({100*after_hours/len(df):.1f}%)"
    )

    # Common keywords in headlines
    print("\n🔑 Common headline patterns:")
    keywords = [
        "offering",
        "price",
        "announces",
        "direct",
        "public",
        "private",
        "warrant",
        "million",
        "share",
        "stock",
        "IPO",
        "secondary",
    ]
    for kw in keywords:
        count = df["headline"].str.lower().str.contains(kw, na=False).sum()
        print(f"   '{kw}': {count:,} ({100*count/len(df):.1f}%)")

    return df


def analyze_prices(df):
    """Analyze price data."""
    print("\n" + "=" * 60)
    print("PRICE DATA ANALYSIS")
    print("=" * 60)

    print(f"\n📊 Shape: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"📅 Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"🏷️  Unique symbols: {df['symbol'].nunique():,}")

    # Calculate returns
    df = df.sort_values(["symbol", "date"])
    df["r_intraday"] = (df["close"] - df["open"]) / df["open"]
    df["r_overnight"] = (
        df.groupby("symbol")["open"].shift(-1) / df["close"] - 1
    )

    print("\n📈 Return statistics:")
    print(
        f"   Intraday (O→C): mean={df['r_intraday'].mean():.4f}, "
        f"std={df['r_intraday'].std():.4f}"
    )
    print(
        f"   Overnight (C→O): mean={df['r_overnight'].mean():.6f}, "
        f"std={df['r_overnight'].std():.4f}"
    )

    # Volume analysis
    print("\n📊 Volume statistics:")
    print(f"   Mean: {df['volume'].mean():,.0f}")
    print(f"   Median: {df['volume'].median():,.0f}")

    # Days per symbol
    days_per_symbol = df.groupby("symbol").size()
    print("\n📆 Trading days per symbol:")
    print(f"   Mean: {days_per_symbol.mean():.1f}")
    print(f"   Median: {days_per_symbol.median():.0f}")

    return df


def analyze_data_overlap(offerings_df, prices_df):
    """Analyze overlap between offerings and prices."""
    print("\n" + "=" * 60)
    print("DATA OVERLAP ANALYSIS")
    print("=" * 60)

    offering_symbols = set(offerings_df["symbol"].unique())
    price_symbols = set(prices_df["symbol"].unique())

    overlap = offering_symbols & price_symbols
    only_offerings = offering_symbols - price_symbols
    only_prices = price_symbols - offering_symbols

    print("\n🔗 Symbol overlap:")
    print(f"   Symbols in both: {len(overlap):,}")
    print(f"   Only in offerings: {len(only_offerings):,}")
    print(f"   Only in prices: {len(only_prices):,}")
    print(
        f"   Coverage: {100*len(overlap)/len(offering_symbols):.1f}% "
        "of offering symbols have price data"
    )


def model_selection_insights(offerings_df, prices_df):
    """Generate data-driven figures for model selection."""
    print("\n" + "=" * 60)
    print("MODEL SELECTION FIGURES")
    print("=" * 60)

    # Data volume metrics
    total_news = len(offerings_df)
    total_symbols = offerings_df["symbol"].nunique()
    avg_news_per_symbol = total_news / total_symbols

    print("\n📊 Data Volume:")
    print(f"   Total news items: {total_news:,}")
    print(f"   Unique symbols: {total_symbols:,}")
    print(f"   Avg news per symbol: {avg_news_per_symbol:.2f}")

    # Temporal coverage
    date_range_days = (
        offerings_df["timestamp"].max() - offerings_df["timestamp"].min()
    ).days
    news_per_day = total_news / max(date_range_days, 1)

    print("\n📅 Temporal Coverage:")
    print(f"   Date range (days): {date_range_days}")
    print(f"   News per day: {news_per_day:.2f}")

    # Text characteristics
    avg_headline_len = offerings_df["headline"].str.len().mean()
    avg_body_len = offerings_df["body"].str.len().mean()

    print("\n📝 Text Characteristics:")
    print(f"   Avg headline length: {avg_headline_len:.0f} chars")
    print(f"   Avg body length: {avg_body_len:.0f} chars")

    # Price data metrics
    if "close" in prices_df.columns:
        price_volatility = (
            prices_df.groupby("symbol")["close"].pct_change().std().mean()
        )
        avg_daily_volume = prices_df["volume"].mean()

        print("\n📈 Price Data Metrics:")
        print(f"   Avg symbol volatility: {price_volatility:.4f}")
        print(f"   Avg daily volume: {avg_daily_volume:,.0f}")


def create_visualizations(offerings_df, prices_df):
    """Create EDA visualizations."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Offerings over time
    ax1 = axes[0, 0]
    offerings_df["date"] = offerings_df["timestamp"].dt.date
    daily_counts = offerings_df.groupby("date").size()
    daily_counts.plot(ax=ax1, alpha=0.7)
    ax1.set_title("Daily Offering News Count")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Count")

    # 2. Time of day distribution
    ax2 = axes[0, 1]
    offerings_df["hour"].hist(bins=24, ax=ax2, edgecolor="black", alpha=0.7)
    ax2.axvline(x=9.5, color="red", linestyle="--", label="Market Open")
    ax2.axvline(x=16, color="red", linestyle="--", label="Market Close")
    ax2.set_title("News Release Time Distribution")
    ax2.set_xlabel("Hour of Day")
    ax2.set_ylabel("Count")
    ax2.legend()

    # 3. Headlines per symbol distribution
    ax3 = axes[1, 0]
    headlines_per = offerings_df.groupby("symbol").size()
    headlines_per.hist(bins=50, ax=ax3, edgecolor="black", alpha=0.7)
    ax3.set_title("Headlines per Symbol Distribution")
    ax3.set_xlabel("Number of Headlines")
    ax3.set_ylabel("Number of Symbols")
    ax3.set_xlim(0, headlines_per.quantile(0.95))

    # 4. Intraday return distribution
    ax4 = axes[1, 1]
    prices_df_clean = prices_df.copy()
    prices_df_clean["r_intraday"] = (
        prices_df_clean["close"] - prices_df_clean["open"]
    ) / prices_df_clean["open"]
    returns = prices_df_clean["r_intraday"].dropna()
    returns = returns[
        (returns > -0.5) & (returns < 0.5)
    ]  # Clip outliers for viz
    returns.hist(bins=100, ax=ax4, edgecolor="black", alpha=0.7)
    ax4.axvline(x=0, color="red", linestyle="--")
    ax4.set_title("Intraday Return Distribution")
    ax4.set_xlabel("Return (Open→Close)")
    ax4.set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "raw_data_overview.png", dpi=150, bbox_inches="tight"
    )
    print(
        f"\n📊 Saved visualization to {OUTPUT_DIR / 'raw_data_overview.png'}"
    )
    plt.close()


def main():
    print("Loading data...")
    offerings_df = load_offerings_data()
    prices_df = load_prices_data()

    offerings_df = analyze_offerings(offerings_df)
    prices_df = analyze_prices(prices_df)
    analyze_data_overlap(offerings_df, prices_df)
    model_selection_insights(offerings_df, prices_df)

    print("\nCreating visualizations...")
    create_visualizations(offerings_df, prices_df)

    print("\n✅ EDA complete! Check outputs/ folder for visualizations.")


if __name__ == "__main__":
    main()
