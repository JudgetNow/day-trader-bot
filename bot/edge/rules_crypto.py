"""Family G: crypto day-trading ideas on hourly bars (UTC days), long only (Alpaca spot can't short).

Costs 20 bp per side: Alpaca charges 0.15% (maker) to 0.25% (taker). That's 40x what SPY costs, so a
crypto idea needs a big average move to survive. Basket: BTC and ETH, equal weight.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .sim import Book


@dataclass
class HourGrid:
    sym: str
    days: np.ndarray          # int yyyymmdd (UTC)
    o: np.ndarray             # (D, 24)
    c: np.ndarray
    ok: np.ndarray            # (D,) all 24 hours present


def build_hour_grid(sym: str, df: pd.DataFrame) -> HourGrid:
    if df is None or df.empty:
        z = np.zeros((0, 24))
        return HourGrid(sym, np.zeros(0, int), z, z, np.zeros(0, bool))
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    keep = idx.minute == 0
    idx, sub = idx[keep], df.loc[keep]
    dints = idx.year * 10000 + idx.month * 100 + idx.day
    days = np.unique(dints)
    row, col = np.searchsorted(days, dints), idx.hour.to_numpy()
    o = np.full((len(days), 24), np.nan)
    c = np.full((len(days), 24), np.nan)
    o[row, col] = sub["open"].to_numpy(float)
    c[row, col] = sub["close"].to_numpy(float)
    return HourGrid(sym, days.astype(int), o, c, np.isfinite(o).all(axis=1) & np.isfinite(c).all(axis=1))


@dataclass
class CRule:
    id: str
    title: str
    fn: Callable
    source: str = ""
    pub: int | None = None


def _hold(g: HourGrid, cond, h_in: int, h_out: int) -> Book:
    """Long from the open of hour h_in to the close of hour h_out on days where cond(g, d) holds."""
    b = Book()
    for d in np.where(g.ok)[0]:
        if cond(g, d):
            b.add(d, 1, g.o[d, h_in], g.c[d, h_out])
    return b


CRULES: list[CRule] = [
    CRule("G1", "First UTC hour up -> long the last UTC hour",
          lambda g: _hold(g, lambda g, d: g.c[d, 0] > g.o[d, 0], 23, 23),
          "Shen, Urquhart & Wang (2022) crypto intraday momentum", 20220101),
    CRule("G2", "Up 2%+ by 12:00 UTC -> long to midnight",
          lambda g: _hold(g, lambda g, d: g.c[d, 11] / g.o[d, 0] - 1 > 0.02, 12, 23), "trend-day folklore"),
    CRule("G3", "Long during the US session (13:00-20:00 UTC) every day",
          lambda g: _hold(g, lambda g, d: True, 13, 19), "time-of-day seasonality"),
    CRule("G4", "Long during the Asia session (00:00-08:00 UTC) every day",
          lambda g: _hold(g, lambda g, d: True, 0, 7), "time-of-day seasonality"),
]
