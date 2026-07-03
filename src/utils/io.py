from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class RawPaths:
    prices_tsv: Path
    offerings_tsvs: list[Path]


def discover_raw_paths(project_root: Path) -> RawPaths:
    prices = project_root / "temp_prices_2021_2024_anon.tsv"
    offerings = sorted(project_root.glob("temp_offerings_*_anon.tsv"))

    if not prices.exists():
        raise FileNotFoundError(f"Missing prices file at: {prices}")
    if not offerings:
        raise FileNotFoundError(
            f"Missing offerings files at: "
            f"{project_root}/temp_offerings_*_anon.tsv"
        )

    return RawPaths(prices_tsv=prices, offerings_tsvs=list(offerings))


def read_prices(prices_tsv: Path) -> pd.DataFrame:
    df = pd.read_csv(prices_tsv, sep="\t")

    required = {"date", "symbol", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"prices missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df["symbol"] = df["symbol"].astype(str)

    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

    df = df.dropna(subset=["date", "symbol", "open", "close"]).copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df


def read_offerings(offerings_tsvs: Iterable[Path]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for p in offerings_tsvs:
        tmp = pd.read_csv(p, sep="\t")
        tmp["source_file"] = p.name
        parts.append(tmp)

    df = pd.concat(parts, ignore_index=True)

    required = {"timestamp", "symbol", "headline"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"offerings missing columns: {sorted(missing)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["symbol"] = df["symbol"].astype(str)
    df["headline"] = df["headline"].astype(str)
    if "body" in df.columns:
        df["body"] = df["body"].astype(str)
    else:
        df["body"] = ""

    df = df.dropna(subset=["timestamp", "symbol", "headline"]).copy()
    df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    return df
