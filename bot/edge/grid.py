"""Day x time-slot price grids: the one shape every rule in the edge search reads.

Slot k of a day covers [9:30 + k*m, 9:30 + (k+1)*m) for bar size m minutes (regular hours only).
  price AT hh:mm      = close of the bar that ENDS at hh:mm   -> slot_end(hh:mm)
  enter/act AT hh:mm  = open of the bar that STARTS at hh:mm  -> slot_start(hh:mm)
Rules decide on a bar's close and trade at the NEXT bar's open, so nothing ever uses a price it
couldn't have seen.
"""
from dataclasses import dataclass, field
from datetime import date
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
OPEN_MIN = 9 * 60 + 30
CLOSE_MIN = 16 * 60


def slot_start(hhmm: str, minutes: int) -> int:
    h, m = map(int, hhmm.split(":"))
    k, rem = divmod(h * 60 + m - OPEN_MIN, minutes)
    if rem or k < 0:
        raise ValueError(f"{hhmm} is not on the {minutes}-minute grid")
    return k


def slot_end(hhmm: str, minutes: int) -> int:
    return slot_start(hhmm, minutes) - 1


def day_int(d) -> int:
    return d.year * 10000 + d.month * 100 + d.day


def int_day(x: int) -> date:
    return date(int(x) // 10000, int(x) // 100 % 100, int(x) % 100)


@dataclass
class Grid:
    sym: str
    minutes: int
    days: np.ndarray            # (D,) int yyyymmdd, ascending
    o: np.ndarray               # (D, S) float64, gaps filled (see build)
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray               # 0 where no trades
    vw: np.ndarray              # bar VWAP (filled with close where no trades)
    valid: np.ndarray           # (D, S) bool: a real bar, not a filled gap
    last: np.ndarray            # (D,) int: last real slot
    half: np.ndarray            # (D,) bool: early close
    ok: np.ndarray              # (D,) bool: full, clean day that rules may trade
    day_close: np.ndarray = field(init=False)
    prev_close: np.ndarray = field(init=False)
    vwap: np.ndarray = field(init=False)      # (D, S) session VWAP up to and including the slot

    def __post_init__(self):
        D = len(self.days)
        rows = np.arange(D)
        self.day_close = np.where(self.last >= 0, self.c[rows, np.maximum(self.last, 0)], np.nan)
        pc = np.r_[np.nan, self.day_close[:-1]]
        # a hole in the data (missing week) must not pose as "yesterday's close"
        if D > 1:
            gaps = np.r_[0, np.diff([int_day(x).toordinal() for x in self.days])]
            pc[gaps > 5] = np.nan
        self.prev_close = pc
        cv = np.cumsum(self.v, axis=1)
        cpv = np.cumsum(self.vw * self.v, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.vwap = np.where(cv > 0, cpv / np.where(cv > 0, cv, 1), self.c)

    @property
    def S(self) -> int:
        return self.o.shape[1]

    def end(self, hhmm: str) -> int:
        return slot_end(hhmm, self.minutes)

    def start(self, hhmm: str) -> int:
        return slot_start(hhmm, self.minutes)

    def day_high(self) -> np.ndarray:
        return np.where(self.valid, self.h, -np.inf).max(axis=1)

    def day_low(self) -> np.ndarray:
        return np.where(self.valid, self.l, np.inf).min(axis=1)

    def day_open(self) -> np.ndarray:
        return self.o[:, 0]


def build_grid(sym: str, df: pd.DataFrame, minutes: int) -> Grid:
    """df: bars indexed by tz-aware bar START times; columns open/high/low/close/volume (+vwap)."""
    S = (CLOSE_MIN - OPEN_MIN) // minutes
    if df is None or df.empty:
        z = np.zeros((0, S))
        return Grid(sym, minutes, np.zeros(0, int), z, z, z, z, z, z, z.astype(bool), np.zeros(0, int),
                    np.zeros(0, bool), np.zeros(0, bool))
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    idx = idx.tz_convert(NY)
    mins = idx.hour * 60 + idx.minute
    keep = (mins >= OPEN_MIN) & (mins < CLOSE_MIN) & ((mins - OPEN_MIN) % minutes == 0)
    idx, mins = idx[keep], mins[keep]
    sub = df.loc[keep]
    dints = idx.year * 10000 + idx.month * 100 + idx.day
    days = np.unique(dints)
    D = len(days)
    row = np.searchsorted(days, dints)
    col = ((mins - OPEN_MIN) // minutes).to_numpy()

    def put(name, fill=np.nan):
        a = np.full((D, S), fill, float)
        if name in sub:
            a[row, col] = sub[name].to_numpy(float)
        return a

    o, h, l, c, v = put("open"), put("high"), put("low"), put("close"), put("volume", 0.0)
    vw = put("vwap") if "vwap" in sub else c.copy()
    valid = ~np.isnan(c)
    v = np.where(valid, np.nan_to_num(v), 0.0)
    vw = np.where(valid & ~np.isnan(vw), vw, c)

    # fill gaps: a bar with no trades = flat at the last traded price
    cf = pd.DataFrame(c).ffill(axis=1).to_numpy()
    first_open = np.full(D, np.nan)
    has = valid.any(axis=1)
    fi = np.argmax(valid, axis=1)
    first_open[has] = o[np.arange(D)[has], fi[has]]
    lead = np.isnan(cf)
    cf = np.where(lead, first_open[:, None], cf)
    o = np.where(valid, o, cf)
    h = np.where(valid, h, cf)
    l = np.where(valid, l, cf)
    vw = np.where(valid, vw, cf)
    c = cf

    last = np.where(has, S - 1 - np.argmax(valid[:, ::-1], axis=1), -1)
    one_pm = (13 * 60 - OPEN_MIN) // minutes
    # Early-close days (1 pm): after-hours trading still fills the afternoon slots, but thinly. Volume after
    # 1 pm is ~80% of the morning's on a normal day and a few % on an early close.
    vol_am, vol_pm = v[:, :one_pm].sum(axis=1), v[:, one_pm:].sum(axis=1)
    half = has & ((last < one_pm) | ((vol_am > 0) & (vol_pm < 0.15 * vol_am)))
    if half.any():                                   # cut those days at 1 pm: later bars are after-hours
        rows = np.where(half)[0]
        valid[np.ix_(rows, np.arange(one_pm, S))] = False
        v[np.ix_(rows, np.arange(one_pm, S))] = 0.0
        am_valid = valid[rows, :one_pm]
        last[rows] = np.where(am_valid.any(axis=1), one_pm - 1 - np.argmax(am_valid[:, ::-1], axis=1), -1)
        for r in rows:                               # afternoon slots: flat at the 1 pm price
            if last[r] >= 0:
                k = last[r]
                o[r, k + 1:] = h[r, k + 1:] = l[r, k + 1:] = c[r, k + 1:] = vw[r, k + 1:] = c[r, k]
    n_valid = valid.sum(axis=1)
    ok = has & ~half & valid[:, 0] & (n_valid >= 0.5 * S) & (last >= S - 2)
    return Grid(sym, minutes, days.astype(int), o, h, l, c, v, vw, valid, last.astype(int), half, ok)
