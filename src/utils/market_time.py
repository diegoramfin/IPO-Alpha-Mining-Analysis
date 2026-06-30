from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


NY_TZ = "America/New_York"


@dataclass(frozen=True)
class SessionTimes:
    market_open: pd.Timestamp
    prev_close: pd.Timestamp


def ensure_ny_tz(ts: pd.Series) -> pd.Series:
    """Ensure timestamps are timezone-aware in NYC time.

    Input data are stated to be NYC time. If timestamps are naive, we localize to
    America/New_York. If already tz-aware, we convert to NYC.
    """

    if ts.dt.tz is None:
        return ts.dt.tz_localize(NY_TZ)
    return ts.dt.tz_convert(NY_TZ)


def session_bounds_for_trading_day(
    trading_day: pd.Timestamp, prev_trading_day: pd.Timestamp
) -> SessionTimes:
    d = pd.Timestamp(trading_day).normalize()
    p = pd.Timestamp(prev_trading_day).normalize()

    market_open = d.tz_localize(NY_TZ) + pd.Timedelta(hours=9, minutes=30)
    prev_close = p.tz_localize(NY_TZ) + pd.Timedelta(hours=16)
    return SessionTimes(market_open=market_open, prev_close=prev_close)
