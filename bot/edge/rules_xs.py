"""Family F: large-cap stock ideas that pick the day's names by ranking, on 30-minute bars.

Universe each day: the 150 most-traded US common stocks over the prior 20 days (price >= $5), using only
information from before that day. Positions: 10 names, equal weight. Costs 2 bp per side.

Stocks that have since delisted aren't in Alpaca's list, which flatters anything long-only. So long-only
ideas are judged on their return MINUS the average universe stock over the same window (as if hedged).
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .sim import Book, walk

K = 10
S10 = 1          # 30-minute grid: the bar starting at 10:00


@dataclass
class XRule:
    id: str
    title: str
    fn: Callable
    source: str = ""
    pub: int | None = None
    kind: str = "long"          # 'long' = long-only (judged vs the average stock); 'ls' = long-short (raw)


FIELDS = ("pc", "o0", "c10", "o10", "c15", "o1530", "close", "h0", "l0", "rv0")


class XData:
    """Per-stock, per-day numbers on a shared calendar (N stocks x D days), built one stock at a time so a
    Pi never holds every stock's full history at once. Bars are kept only for days a stock is a member."""

    def __init__(self, days, members_by_day: dict):
        self.days = np.asarray(days)
        self.members_by_day = {int(d): set(v) for d, v in members_by_day.items()}
        self.syms: list[str] = []
        self._cols = {k: [] for k in FIELDS}
        self._ok: list[np.ndarray] = []
        self._bar_idx: list[np.ndarray] = []
        self._bars: list[np.ndarray] = []
        self.S, self.minutes = 13, 30

    def add(self, sym: str, g):
        D = len(self.days)
        cols = {k: np.full(D, np.nan, np.float32) for k in FIELDS}
        okd = np.zeros(D, bool)
        bar_idx = np.full(D, -1, np.int32)
        bars = np.zeros((0, 4, g.S), np.float32)
        if len(g.days):
            pos = np.searchsorted(self.days, g.days)
            inside = (pos < D) & (self.days[np.minimum(pos, D - 1)] == g.days)
            ok = inside & g.ok & np.isfinite(g.prev_close)
            r, cpos = np.where(ok)[0], pos[ok]
            e10, s10, e15, s1530 = g.end("10:00"), g.start("10:00"), g.end("15:00"), g.start("15:30")
            okd[cpos] = True
            cols["pc"][cpos] = g.prev_close[r]
            cols["o0"][cpos] = g.o[r, 0]
            cols["c10"][cpos] = g.c[r, e10]
            cols["o10"][cpos] = g.o[r, s10]
            cols["c15"][cpos] = g.c[r, e15]
            cols["o1530"][cpos] = g.o[r, s1530]
            cols["close"][cpos] = g.c[r, g.S - 1]
            cols["h0"][cpos] = g.h[r, :s10].max(axis=1)
            cols["l0"][cpos] = g.l[r, :s10].min(axis=1)
            v0 = pd.Series(np.where(g.ok, g.v[:, :s10].sum(axis=1), np.nan))
            avg = v0.rolling(14, min_periods=10).mean().shift(1).to_numpy()       # prior days only
            with np.errstate(divide="ignore", invalid="ignore"):
                cols["rv0"][cpos] = (v0.to_numpy() / avg)[r]
            mem = np.array([sym in self.members_by_day.get(int(self.days[c]), ()) for c in cpos], bool) \
                if len(cpos) else np.zeros(0, bool)
            keep_r, keep_c = r[mem], cpos[mem]
            bar_idx[keep_c] = np.arange(len(keep_r))
            bars = np.stack([g.o[keep_r], g.h[keep_r], g.l[keep_r], g.c[keep_r]], axis=1).astype(np.float32)
        self.syms.append(sym)
        for k in FIELDS:
            self._cols[k].append(cols[k])
        self._ok.append(okd)
        self._bar_idx.append(bar_idx)
        self._bars.append(bars)

    def finish(self) -> "XData":
        N, D = len(self.syms), len(self.days)
        for k in FIELDS:
            setattr(self, k, np.vstack(self._cols[k]).astype(np.float64) if N else np.zeros((0, D)))
        self.ok = np.vstack(self._ok) if N else np.zeros((0, D), bool)
        self._cols = None
        idx = {s: i for i, s in enumerate(self.syms)}
        self.members = []
        for d, day in enumerate(self.days):
            m = [idx[s] for s in self.members_by_day.get(int(day), ()) if s in idx]
            self.members.append(np.array([i for i in m if self.ok[i, d] and self._bar_idx[i][d] >= 0], int))
        return self

    def bar(self, i: int, d: int):
        """(o, h, l, c) 30-minute rows of stock i on day d (member days only)."""
        b = self._bars[i][self._bar_idx[i][d]].astype(np.float64)
        return b[0], b[1], b[2], b[3]


def _pick(vals: np.ndarray, members: np.ndarray, k: int, top: bool) -> np.ndarray:
    v = vals[members]
    good = np.isfinite(v)
    members, v = members[good], v[good]
    if len(members) < 3 * k:                        # too thin a day to rank meaningfully
        return np.zeros(0, int)
    order = np.argsort(-v if top else v, kind="stable")
    return members[order[:k]]


def _window(x: XData, window: str):
    return (x.o1530, x.close) if window == "lh" else (x.o10, x.close)


def _ranked(x: XData, signal, window: str, top: bool, k: int = K, short=False):
    """Buy (or short) the k names ranked top/bottom by `signal`, equal weight. Returns (book, hedge) where
    hedge[d] = invested weight x average universe return over the same window."""
    b, hedge = Book(), np.zeros(len(x.days))
    ent, ex = _window(x, window)
    for d, mem in enumerate(x.members):
        if not len(mem):
            continue
        pick = _pick(signal[:, d], mem, k, top)
        if not len(pick):
            continue
        for i in pick:
            b.add(d, -1 if short else 1, ent[i, d], ex[i, d], 1.0 / k)
        r = ex[mem, d] / ent[mem, d] - 1
        hedge[d] = (len(pick) / k) * np.nanmean(r) * (-1 if short else 1)
    return b, hedge


def f_eod_rev(x, ls=False):
    rod3 = x.c15 / x.pc - 1
    lb, lh = _ranked(x, rod3, "lh", top=False)
    if not ls:
        return lb, lh
    sb, sh = _ranked(x, rod3, "lh", top=True, short=True)
    return _merge_half(lb, sb, len(x.days))


def _merge_half(a: Book, b: Book, D: int):
    out = Book()
    for bk in (a, b):
        for i in range(len(bk)):
            out.add(bk.d[i], bk.side[i], bk.entry[i], bk.exit[i], 0.5 * bk.w[i])
    return out, np.zeros(D)


def f_onfh(x, top):
    return _ranked(x, x.c10 / x.pc - 1, "day", top=top)


def f_fh_lh(x):
    return _ranked(x, x.c10 / x.pc - 1, "lh", top=True)


def f_sip_orb(x, long_only=False, min_rv=2.0):
    """Stocks in play: the 10 names with the most unusual first-half-hour volume (>= 2x normal) trade in
    the direction of their first 30-minute bar from 10:00, stop at its other end, out at the close.
    (Zarattini, Barbon & Aziz 2024 use 5-minute bars; this is the 30-minute version.)"""
    b, hedge = Book(), np.zeros(len(x.days))
    for d, mem in enumerate(x.members):
        if not len(mem):
            continue
        rv = x.rv0[mem, d]
        good = np.isfinite(rv) & (rv >= min_rv)
        pick = mem[good][np.argsort(-rv[good], kind="stable")][:K]
        w_used = 0.0
        for i in pick:
            o0, c10 = x.o0[i, d], x.c10[i, d]
            side = 1 if c10 > o0 else (-1 if c10 < o0 else 0)
            if side == 0 or (long_only and side < 0):
                continue
            o, h, l, c = x.bar(i, d)
            entry = o[S10]
            stop = x.l0[i, d] if side > 0 else x.h0[i, d]
            if (entry - stop) * side <= 0:
                continue
            b.add(d, side, entry, walk(o, h, l, c, side, S10, stop=stop), 1.0 / K)
            w_used += 1.0 / K
        if long_only and w_used:
            r = x.close[mem, d] / x.o10[mem, d] - 1
            hedge[d] = w_used * np.nanmean(r)
    return b, hedge


XRULES: list[XRule] = [
    XRule("F1", "15:30: buy the 10 biggest losers since yesterday's close (to 15:00), hold to close",
          lambda x: f_eod_rev(x), "Baltussen, Da & Soebhag 'End-of-day reversal' (2024)", 20250101, "long"),
    XRule("F2", "Same, plus short the 10 biggest winners (long-short)", lambda x: f_eod_rev(x, ls=True),
          "Baltussen, Da & Soebhag (2024)", 20250101, "ls"),
    XRule("F3", "10:00: buy the 10 biggest losers since yesterday's close, hold to close",
          lambda x: f_onfh(x, top=False), "overnight-intraday reversal (Lou, Polk & Skouras 2019)", 20190101,
          "long"),
    XRule("F4", "10:00: buy the 10 biggest winners since yesterday's close, hold to close",
          lambda x: f_onfh(x, top=True), "intraday momentum, cross-section", None, "long"),
    XRule("F5", "15:30: buy the 10 strongest first half-hours, hold to close",
          f_fh_lh, "cross-sectional intraday momentum (Southampton thesis 2021)", 20210101, "long"),
    XRule("F6", "Stocks in play (2x volume): first 30-min bar direction, stop other end (long-short)",
          lambda x: f_sip_orb(x), "Zarattini, Barbon & Aziz (2024), 30-min version", 20240201, "ls"),
    XRule("F7", "Same, long side only", lambda x: f_sip_orb(x, long_only=True),
          "Zarattini, Barbon & Aziz (2024), 30-min version", 20240201, "long"),
]
