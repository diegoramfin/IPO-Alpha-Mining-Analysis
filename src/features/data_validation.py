from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _load_processed(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    proc = project_root / "data" / "processed"
    ds_path = proc / "dataset_news_days.csv.gz"
    news_path = proc / "news_overnight_filtered.csv.gz"

    if not ds_path.exists() or not news_path.exists():
        raise FileNotFoundError(
            "Missing processed outputs. Run: python -m src.features.build_dataset"
        )

    df = pd.read_csv(ds_path)
    df_news = pd.read_csv(news_path)
    df_news["timestamp"] = pd.to_datetime(df_news["timestamp"], utc=True).dt.tz_convert(
        "America/New_York"
    )
    df_news["trading_date"] = pd.to_datetime(df_news["trading_date"]).dt.normalize()
    return df, df_news


def run_negative_eda(project_root: Path) -> None:
    out_dir = project_root / "data" / "processed"
    df, df_news = _load_processed(project_root)

    # 1) Distribution of news timestamps relative to market open
    # seconds-to-open: negative means before open
    market_open = df_news["trading_date"].dt.tz_localize(
        "America/New_York"
    ) + pd.Timedelta(hours=9, minutes=30)
    sec_to_open = (df_news["timestamp"] - market_open).dt.total_seconds()

    ts_summary = pd.DataFrame(
        {
            "n": [int(sec_to_open.notna().sum())],
            "min_sec_to_open": [float(np.nanmin(sec_to_open))],
            "p01_sec_to_open": [float(np.nanpercentile(sec_to_open, 1))],
            "p05_sec_to_open": [float(np.nanpercentile(sec_to_open, 5))],
            "median_sec_to_open": [float(np.nanpercentile(sec_to_open, 50))],
            "p95_sec_to_open": [float(np.nanpercentile(sec_to_open, 95))],
            "p99_sec_to_open": [float(np.nanpercentile(sec_to_open, 99))],
            "max_sec_to_open": [float(np.nanmax(sec_to_open))],
        }
    )

    # 2) % of total trading days that have overnight news
    all_days = (
        df[["symbol", "trading_date"]]
        .drop_duplicates()
        .rename(columns={"trading_date": "date"})
    )

    # load full price calendar for denominator
    prices_path = project_root / "data" / "raw" / "temp_prices_2021_2024_anon.tsv"
    prices = pd.read_csv(prices_path, sep="\t", usecols=["date", "symbol"])
    prices["date"] = pd.to_datetime(prices["date"]).dt.normalize()

    denom = prices.drop_duplicates().shape[0]
    numer = all_days.shape[0]
    coverage = pd.DataFrame(
        {
            "news_days": [int(numer)],
            "total_trading_days": [int(denom)],
            "pct_days_with_news": [float(numer / denom) if denom > 0 else float("nan")],
        }
    )

    # 3) Distribution of r_CO and r_OC
    ret_summary = pd.DataFrame(
        {
            "metric": ["r_CO", "r_OC"],
            "n": [
                int(df["r_CO"].notna().sum()),
                int(df["r_OC"].notna().sum()),
            ],
            "mean": [float(df["r_CO"].mean()), float(df["r_OC"].mean())],
            "std": [
                float(df["r_CO"].std(ddof=1)),
                float(df["r_OC"].std(ddof=1)),
            ],
            "p01": [
                float(df["r_CO"].quantile(0.01)),
                float(df["r_OC"].quantile(0.01)),
            ],
            "p50": [
                float(df["r_CO"].quantile(0.50)),
                float(df["r_OC"].quantile(0.50)),
            ],
            "p99": [
                float(df["r_CO"].quantile(0.99)),
                float(df["r_OC"].quantile(0.99)),
            ],
        }
    )

    # 4) Correlation between r_CO and r_OC
    corr = pd.DataFrame(
        {"corr_rCO_rOC": [float(df[["r_CO", "r_OC"]].corr().iloc[0, 1])]}
    )

    # 5) Number of headlines per (ticker, date)
    headline_summary = pd.DataFrame(
        {
            "n_news_days": [int(df["num_headlines"].notna().sum())],
            "mean": [float(df["num_headlines"].mean())],
            "p50": [float(df["num_headlines"].quantile(0.50))],
            "p90": [float(df["num_headlines"].quantile(0.90))],
            "p99": [float(df["num_headlines"].quantile(0.99))],
            "max": [float(df["num_headlines"].max())],
        }
    )

    ts_summary.to_csv(out_dir / "eda_timestamp_relative_to_open.csv", index=False)
    coverage.to_csv(out_dir / "eda_news_day_coverage.csv", index=False)
    ret_summary.to_csv(out_dir / "eda_return_summary.csv", index=False)
    corr.to_csv(out_dir / "eda_return_corr.csv", index=False)
    headline_summary.to_csv(out_dir / "eda_headline_count_summary.csv", index=False)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    run_negative_eda(project_root)


if __name__ == "__main__":
    main()
