"""Synthetic intraday bars for testing the edge search: realistic shape, known truth.

make_bars(...) -> DataFrame of bars (5- or 30-minute), indexed by UTC bar-start times, covering every
weekday in [start, end] except a few holidays, with early-close days. Prices follow a 1-minute random
walk, and each bar's high/low are the true extremes of that path (so breakout fills are honest).
No edge exists unless `plant` adds one:
    plant="gao":   the last half-hour drifts k in the direction of the day's first half-hour (incl. the gap)
"""
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
HOLIDAYS = {(1, 1), (7, 4), (12, 25)}
HALF_DAYS = {(7, 3), (12, 24)}


def trading_days(start: date, end: date):
    d = start
    while d <= end:
        if d.weekday() < 5 and (d.month, d.day) not in HOLIDAYS:
            yield d
        d += timedelta(1)


def make_bars(seed=0, start=date(2016, 1, 4), end=date(2026, 11, 30), minutes=5, daily_vol=0.01,
              gap_vol=0.004, plant=None, k=0.0006, p0=100.0, drop_bar_prob=0.0, steps_per_min=60):
    """1-second random walk by default, so a bar's high/low are its path's true extremes and a level is
    crossed without a meaningful jump (like real ticks)."""
    rng = np.random.default_rng(seed)
    spm = steps_per_min
    step_vol = daily_vol / np.sqrt(390 * spm)
    idx, rows = [], []
    price = p0
    for d in trading_days(start, end):
        n_min = 210 if (d.month, d.day) in HALF_DAYS else 390
        prev_close = price
        price *= np.exp(rng.normal(0, gap_vol))
        steps = rng.normal(0, step_vol, n_min * spm)
        if plant == "gao" and n_min == 390:
            fh = np.exp(steps[:30 * spm].sum()) * price / prev_close - 1
            steps[360 * spm:] += np.sign(fh) * k / (30 * spm)
        path = price * np.exp(np.cumsum(steps))
        n_bars, per = n_min // minutes, minutes * spm
        segs = path.reshape(n_bars, per)
        opens = np.r_[price, segs[:-1, -1]]
        closes = segs[:, -1]
        highs = np.maximum(segs.max(axis=1), opens)
        lows = np.minimum(segs.min(axis=1), opens)
        vwaps = segs.mean(axis=1)
        vols = rng.integers(1_000, 50_000, n_bars).astype(float)
        t0 = datetime.combine(d, time(9, 30), NY)
        keep = np.ones(n_bars, bool)
        if drop_bar_prob:
            keep[1:] = rng.random(n_bars - 1) >= drop_bar_prob
        for j in np.where(keep)[0]:
            rows.append((opens[j], highs[j], lows[j], closes[j], vols[j], vwaps[j]))
            idx.append(t0 + timedelta(minutes=minutes * int(j)))
        price = closes[-1]
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume", "vwap"],
                        index=pd.DatetimeIndex(idx).tz_convert("UTC"))
