"""Every index-ETF idea in the search, as exact rules on 5-minute bars. Settings come from the source.

Families
  A  market intraday momentum (papers: Gao et al. 2018; Baltussen et al. 2021; Zarattini et al. 2024)
  B  the open: gaps, opening-range breakouts (Zarattini & Aziz 2023), opening fades
  C  chart markers traders use (EMA, MACD, RSI, Bollinger, VWAP, Supertrend, pivots, ...), textbook settings
  D  calendar (FOMC days, pre-holiday, turn of month, options expiry, weekdays, after big days)
  E  the strongest-motivated ideas again, only in the volatility regime their papers say they need
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import calendar as cal
from . import ind
from .grid import Grid
from .sim import Book, run_machine, run_target, stop_entry, walk

HALF_HOURS = ["10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00", "14:30",
              "15:00", "15:30"]


@dataclass
class Rule:
    id: str
    title: str
    fn: Callable
    source: str = ""
    pub: int | None = None       # yyyymmdd the idea was published (None = folklore / textbook)
    sides: str = "both"          # 'both' / 'long': may be tested in reverse if it loses reliably.
    #                              'levels': uses stop/target/breakout fills, which are deliberately
    #                              pessimistic; reversed, that pessimism would become a free gain, so never.


class Ctx:
    """Everything a rule may know about a day before it trades (all from earlier days or the open)."""

    def __init__(self, g: Grid):
        self.g = g
        D = len(g.days)
        self.ret = g.day_close / g.prev_close - 1.0                       # close-to-close, NaN after holes
        s = pd.Series(self.ret)
        self.sigma = s.rolling(14, min_periods=14).std().shift(1).to_numpy()   # prior 14 days only
        sig = pd.Series(self.sigma)
        self.sig_pct = sig.rolling(252, min_periods=200).apply(
            lambda w: np.mean(w[:-1] < w[-1]) if np.isfinite(w[-1]) else np.nan, raw=True).to_numpy()
        self.prev_ret = np.r_[np.nan, self.ret[:-1]]
        self.active = np.where(g.ok & np.isfinite(g.prev_close))[0]
        hi, lo = g.day_high(), g.day_low()
        known = np.isfinite(g.prev_close)
        self.pdh = np.where(known, _shift(hi, 1), np.nan)
        self.pdl = np.where(known, _shift(lo, 1), np.nan)
        known2 = known & _shift(known.astype(float), 1, 0.0).astype(bool)
        self.ppdh = np.where(known2, _shift(hi, 2), np.nan)
        self.ppdl = np.where(known2, _shift(lo, 2), np.nan)
        rng = pd.Series(hi - lo)
        prev_rng = rng.shift(1)
        self.nr7 = (prev_rng < rng.shift(2).rolling(6, min_periods=6).min()).to_numpy() & known
        # Zarattini et al. noise area: mean |move from the open| at each half hour over the prior 14 days
        self.dec = [g.end(t) for t in HALF_HOURS] if g.minutes <= 30 else []
        self.noise = np.full((D, g.S), np.nan)
        okr = np.where(g.ok)[0]
        if len(okr) and self.dec:
            M = np.abs(g.c[okr][:, self.dec] / g.o[okr, 0][:, None] - 1.0)
            roll = pd.DataFrame(M).rolling(14, min_periods=14).mean().shift(1).to_numpy()
            self.noise[np.ix_(okr, self.dec)] = roll
        self._ind = None

    def days_where(self, mask) -> np.ndarray:
        m = np.zeros(len(self.g.days), bool)
        m[self.active] = True
        return np.where(m & np.asarray(mask, bool))[0]

    def indicators(self) -> dict:
        """Indicator grids, computed once per symbol on the continuous 5-minute series."""
        if self._ind is None:
            g = self.g
            mask, o, h, l, c = ind.series(g)
            G = lambda x: ind.to_grid(mask, x)
            bl, bm, bu = ind.bollinger(c)
            m, sg = ind.macd(c)
            dh, dl = ind.donchian(h, l)
            k, d = ind.stochastic(h, l, c)
            kp, dp = _shift(k, 1), _shift(d, 1)
            cross_up, cross_dn = (k > d) & (kp <= dp), (k < d) & (kp >= dp)
            ha = ind.heikin_ashi_color(o, h, l, c)
            hap = _shift(ha, 1)
            ha_state = np.where((ha > 0) & (hap > 0), 1.0, np.where((ha < 0) & (hap < 0), -1.0, np.nan))
            ha_state = pd.Series(ha_state).ffill().to_numpy()          # hold until 2 candles of the other colour
            e20, a10 = ind.ema(c, 20), ind.atr(h, l, c, 10)
            self._ind = {
                "ema9": G(ind.ema(c, 9)), "ema21": G(ind.ema(c, 21)), "macd": G(m), "macd_sig": G(sg),
                "rsi14": G(ind.rsi(c, 14)), "rsi2": G(ind.rsi(c, 2)), "bb_lo": G(bl), "bb_mid": G(bm),
                "bb_up": G(bu), "dch": G(dh), "dcl": G(dl), "st": G(ind.supertrend(h, l, c)),
                "k": G(k), "d": G(d), "kc_mid": G(e20), "kc_up": G(e20 + 2 * a10), "kc_lo": G(e20 - 2 * a10),
                "k_up": G(cross_up.astype(float)) > 0, "k_dn": G(cross_dn.astype(float)) > 0,
                "ha_state": G(ha_state), "adx": G(ind.adx(h, l, c)),
            }
        return self._ind


def _shift(a, k: int, fill=np.nan) -> np.ndarray:
    """a shifted k places later along its first axis (value i = a[i-k]); the first k become `fill`."""
    a = np.asarray(a, float)
    out = np.full_like(a, fill)
    if k < len(a):
        out[k:] = a[: len(a) - k]
    return out


def _sgn(x) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


# ------------------------------------------------------------------ A: market intraday momentum
def a_gao(g, x, need_r12=False, days=None):
    b, s10, s1500, s1530, e1530, L = Book(), g.end("10:00"), g.end("15:00"), g.start("15:30"), g.end("15:30"), g.S - 1
    for d in (x.active if days is None else days):
        side = _sgn(g.c[d, s10] / g.prev_close[d] - 1)
        if need_r12 and side != _sgn(g.c[d, e1530] / g.c[d, s1500] - 1):
            continue
        b.add(d, side, g.o[d, s1530], g.c[d, L], t=s1530)
    return b


def a_rod(g, x, thresh=0.0, vol_mult=None):
    b, e1530, s1530, L = Book(), g.end("15:30"), g.start("15:30"), g.S - 1
    for d in x.active:
        r = g.c[d, e1530] / g.prev_close[d] - 1
        lim = thresh if vol_mult is None else vol_mult * x.sigma[d]
        if not np.isfinite(lim) or abs(r) <= lim:
            continue
        b.add(d, _sgn(r), g.o[d, s1530], g.c[d, L], t=s1530)
    return b


def a_noise(g, x, mode="vwap", days=None):
    """Zarattini, Aziz & Barbon (2024): trade breaks out of the 'noise area' at each half hour; stop at
    the band (and VWAP in the full version); flat at the close."""
    b, L = Book(), g.S - 1
    dec = x.dec
    for d in (x.active if days is None else days):
        nz = x.noise[d, dec]
        if not np.all(np.isfinite(nz)):
            continue
        up_base, dn_base = max(g.o[d, 0], g.prev_close[d]), min(g.o[d, 0], g.prev_close[d])
        pos, entry, t_in = 0, 0.0, -1
        for s, sig in zip(dec, nz):
            ub, lb = up_base * (1 + sig), dn_base * (1 - sig)
            p, px = g.c[d, s], g.o[d, s + 1]
            if pos == 1:
                stop = max(ub, g.vwap[d, s]) if mode == "vwap" else lb
                if p < stop:
                    b.add(d, 1, entry, px, t=t_in)
                    pos = 0
            elif pos == -1:
                stop = min(lb, g.vwap[d, s]) if mode == "vwap" else ub
                if p > stop:
                    b.add(d, -1, entry, px, t=t_in)
                    pos = 0
            if pos == 0:
                if p > ub:
                    pos, entry, t_in = 1, px, s + 1
                elif p < lb:
                    pos, entry, t_in = -1, px, s + 1
        if pos:
            b.add(d, pos, entry, g.c[d, L], t=t_in)
    return b


def a_noise_vt(g, x):
    """Same, sized as the paper: 2% daily-vol target from the prior 14 days, at most 4x."""
    w = np.minimum(4.0, 0.02 / x.sigma)
    return a_noise(g, x, "vwap").scaled(w)


def a_hold_from(g, x, signal_end, entry_start, from_open=False):
    b, se, es, L = Book(), g.end(signal_end), g.start(entry_start), g.S - 1
    for d in x.active:
        base = g.o[d, 0] if from_open else g.prev_close[d]
        b.add(d, _sgn(g.c[d, se] / base - 1), g.o[d, es], g.c[d, L], t=es)
    return b


# ------------------------------------------------------------------ B: the open
def b_gap_fade(g, x, min_gap=0.003, to_fill=False, days=None):
    b, L = Book(), g.S - 1
    for d in (x.active if days is None else days):
        pc = g.prev_close[d]
        gap = g.o[d, 0] / pc - 1
        if abs(gap) < min_gap:
            continue
        side, entry = -_sgn(gap), g.o[d, 1]
        if not to_fill:
            b.add(d, side, entry, g.c[d, L], t=1)
        elif (side < 0 and entry > pc) or (side > 0 and entry < pc):     # gap not already filled
            b.add(d, side, entry, walk(g.o[d], g.h[d], g.l[d], g.c[d], side, 1, target=pc), t=1)
    return b


def b_orb5_candle(g, x, risk_sized=False, days=None):
    """Zarattini & Aziz (2023): direction of the first 5-minute candle, enter at the second candle's open,
    stop at the other end of the first candle, target 10x the risk, else out at the close."""
    b = Book()
    for d in (x.active if days is None else days):
        o0, c0, h0, l0 = g.o[d, 0], g.c[d, 0], g.h[d, 0], g.l[d, 0]
        if abs(c0 / o0 - 1) < 1e-4:                    # doji: no trade
            continue
        side, entry = _sgn(c0 - o0), g.o[d, 1]
        stop = l0 if side > 0 else h0
        risk = (entry - stop) * side
        if risk <= 0:
            continue
        ex = walk(g.o[d], g.h[d], g.l[d], g.c[d], side, 1, stop=stop, target=entry + side * 10 * risk)
        b.add(d, side, entry, ex, min(4.0, 0.01 / (risk / entry)) if risk_sized else 1.0, t=1)
    return b


def _breakout(g, d, hi, lo, j0, j1, stop_hi=None, stop_lo=None):
    """First break of hi (long) or lo (short) on bars j0..j1. Returns (side, entry, exit, bar) or None."""
    o, h, l, c = g.o[d], g.h[d], g.l[d], g.c[d]
    for j in range(j0, j1 + 1):
        up, dn = h[j] > hi, l[j] < lo
        if up and dn:
            return None                                   # can't tell which came first: skip the day
        if up or dn:
            side = 1 if up else -1
            entry = stop_entry(o[j], hi if up else lo, side)
            stop = (stop_lo if up else stop_hi)
            stop = np.nan if stop is None else stop
            return side, entry, walk(o, h, l, c, side, j, stop=stop, entry_at_open=False), j
    return None


def b_orb(g, x, n_bars, days=None):
    b, last_j = Book(), g.end("15:30")
    for d in (x.active if days is None else days):
        hi, lo = g.h[d, :n_bars].max(), g.l[d, :n_bars].min()
        r = _breakout(g, d, hi, lo, n_bars, last_j, stop_hi=hi, stop_lo=lo)
        if r:
            b.add(d, r[0], r[1], r[2], t=r[3])
    return b


def b_open_fade(g, x, min_move=0.005):
    b, s10, e10, L = Book(), g.start("10:00"), g.end("10:00"), g.S - 1
    for d in x.active:
        m = g.c[d, e10] / g.o[d, 0] - 1
        if abs(m) >= min_move:
            b.add(d, -_sgn(m), g.o[d, s10], g.c[d, L], t=s10)
    return b


# ------------------------------------------------------------------ C: chart markers
FIRST = 2                # first signal on the 9:45 bar close


def _m(g, x, el, es, xl, xs, reverse=False, first=FIRST):
    return run_machine(g, x.active, el, es, xl, xs, first=first, last_entry=g.end("15:30"), reverse=reverse)


def _t(g, x, want, first=FIRST):
    return run_target(g, x.active, want, first=first, last_entry=g.end("15:30"))


def c_ema(g, x):
    i = x.indicators()
    return _t(g, x, np.sign(i["ema9"] - i["ema21"]))


def c_macd(g, x):
    i = x.indicators()
    return _t(g, x, np.sign(i["macd"] - i["macd_sig"]))


def c_rsi_rev(g, x, key="rsi14", lo=30, hi=70):
    r = x.indicators()[key]
    return _m(g, x, r < lo, r > hi, r > 50, r < 50)


def c_rsi_mom(g, x):
    r = x.indicators()["rsi14"]
    return _m(g, x, r > 70, r < 30, r < 50, r > 50)


def c_bb_rev(g, x):
    i, c = x.indicators(), g.c
    return _m(g, x, c < i["bb_lo"], c > i["bb_up"], c >= i["bb_mid"], c <= i["bb_mid"])


def c_bb_break(g, x):
    i, c = x.indicators(), g.c
    return _m(g, x, c > i["bb_up"], c < i["bb_lo"], c < i["bb_mid"], c > i["bb_mid"])


def c_vwap_trend(g, x):
    return _t(g, x, np.sign(g.c - g.vwap), first=g.end("10:00"))


def c_vwap_rev(g, x):
    dev = g.c / g.vwap - 1
    thr = (0.5 * x.sigma)[:, None]
    return _m(g, x, dev < -thr, dev > thr, dev >= 0, dev <= 0, first=g.end("10:00"))


def c_donchian(g, x):
    i, c = x.indicators(), g.c
    up, dn = c > i["dch"], c < i["dcl"]
    return _m(g, x, up, dn, np.zeros_like(up), np.zeros_like(dn), reverse=True)


def c_supertrend(g, x):
    return _t(g, x, x.indicators()["st"])


def c_stoch(g, x):
    i = x.indicators()
    k = i["k"]
    return _m(g, x, i["k_up"] & (k < 20), i["k_dn"] & (k > 80), k > 80, k < 20)


def c_keltner(g, x):
    i, c = x.indicators(), g.c
    return _m(g, x, c > i["kc_up"], c < i["kc_lo"], c < i["kc_mid"], c > i["kc_mid"])


def c_heikin(g, x):
    return _t(g, x, x.indicators()["ha_state"])


def c_ema_adx(g, x):
    i = x.indicators()
    return _t(g, x, np.where(i["adx"] > 25, np.sign(i["ema9"] - i["ema21"]), 0.0))


def c_pdhl_break(g, x, inside_only=False):
    b, last_j = Book(), g.end("15:30")
    for d in x.active:
        hi, lo = x.pdh[d], x.pdl[d]
        if not (np.isfinite(hi) and np.isfinite(lo)) or not (lo <= g.o[d, 0] <= hi):
            continue
        if inside_only:
            if not (np.isfinite(x.ppdh[d]) and hi < x.ppdh[d] and lo > x.ppdl[d]):
                continue
            r = _breakout(g, d, hi, lo, 0, last_j, stop_hi=hi, stop_lo=lo)
        else:
            r = _breakout(g, d, hi, lo, 0, last_j)
        if r:
            b.add(d, r[0], r[1], r[2], t=r[3])
    return b


def c_pivot(g, x):
    b, last_s = Book(), g.end("15:30") - 1
    for d in x.active:
        H, Lo, C = x.pdh[d], x.pdl[d], g.prev_close[d]
        if not (np.isfinite(H) and np.isfinite(Lo)):
            continue
        P = (H + Lo + C) / 3
        S1, R1, S2, R2 = 2 * P - H, 2 * P - Lo, P - (H - Lo), P + (H - Lo)
        o, h, l, c = g.o[d], g.h[d], g.l[d], g.c[d]
        for s in range(FIRST, last_s + 1):
            if l[s] <= S1 < c[s] and S2 < o[s + 1] < P:
                b.add(d, 1, o[s + 1], walk(o, h, l, c, 1, s + 1, stop=S2, target=P), t=s + 1)
                break
            if h[s] >= R1 > c[s] and P < o[s + 1] < R2:
                b.add(d, -1, o[s + 1], walk(o, h, l, c, -1, s + 1, stop=R2, target=P), t=s + 1)
                break
    return b


def c_nr7_orb30(g, x):
    return b_orb(g, x, g.start("10:00"), days=x.days_where(x.nr7))


def c_power_hour(g, x):
    b, e14, e15, s15, L = Book(), g.end("14:00"), g.end("15:00"), g.start("15:00"), g.S - 1
    for d in x.active:
        b.add(d, _sgn(g.c[d, e15] / g.c[d, e14] - 1), g.o[d, s15], g.c[d, L], t=s15)
    return b


def c_drive_pullback(g, x):
    """Opening drive (first 30 min moves 0.3 daily-sigma), then the first pullback to VWAP that holds:
    enter with the drive, stop at the day's extreme so far."""
    b, e10, last_s, L = Book(), g.end("10:00"), g.end("14:00"), g.S - 1
    for d in x.active:
        sig = x.sigma[d]
        drive = g.c[d, e10] / g.o[d, 0] - 1
        if not np.isfinite(sig) or abs(drive) < 0.3 * sig:
            continue
        D = _sgn(drive)
        o, h, l, c, vw = g.o[d], g.h[d], g.l[d], g.c[d], g.vwap[d]
        for s in range(e10 + 1, last_s + 1):
            if D > 0 and l[s] <= vw[s] < c[s]:
                stop = l[: s + 1].min()
            elif D < 0 and h[s] >= vw[s] > c[s]:
                stop = h[: s + 1].max()
            else:
                continue
            entry = o[s + 1]
            if (entry - stop) * D > 0:
                b.add(d, D, entry, walk(o, h, l, c, D, s + 1, stop=stop), t=s + 1)
            break
    return b


# ------------------------------------------------------------------ D: calendar
def d_open_close(g, x, mask, start="09:30", end=None):
    b = Book()
    k = g.start(start)
    e = g.S - 1 if end is None else g.end(end)
    for d in x.days_where(mask):
        b.add(d, 1, g.o[d, k], g.c[d, e], t=k)
    return b


def d_after_big(g, x, sign):
    m = sign * x.prev_ret > 1.5 * x.sigma
    return d_open_close(g, x, np.nan_to_num(m, nan=0).astype(bool))


# ------------------------------------------------------------------ E: regime-conditioned
def _hi_vol(x):
    return x.days_where(np.nan_to_num(x.sig_pct, nan=0.5) >= 2 / 3) if np.isfinite(x.sig_pct).any() else []


def _lo_vol(x):
    return x.days_where(np.nan_to_num(x.sig_pct, nan=0.5) <= 1 / 3) if np.isfinite(x.sig_pct).any() else []


Z24 = 20250201     # Zarattini/Aziz/Barbon's updated results run to Jan 2025

RULES: list[Rule] = [
    Rule("A1", "Gao: first half-hour direction -> trade the last half-hour", lambda g, x: a_gao(g, x),
         "Gao, Han, Li & Zhou (JFE 2018)", 20140801),
    Rule("A2", "Gao: first AND 12th half-hour agree -> trade the last half-hour",
         lambda g, x: a_gao(g, x, need_r12=True), "Gao, Han, Li & Zhou (JFE 2018)", 20140801),
    Rule("A3", "Day's direction at 15:30 -> ride it into the close", lambda g, x: a_rod(g, x),
         "Baltussen, Da, Lammers & Martens (JFE 2021)", 20190101),
    Rule("A4", "Up/down 1%+ by 15:30 -> ride it into the close (hedging flows)",
         lambda g, x: a_rod(g, x, 0.01), "Baltussen et al. 2021; leveraged-ETF rebalancing", 20190101),
    Rule("A5", "Moved 1 daily-sigma+ by 15:30 -> ride it into the close",
         lambda g, x: a_rod(g, x, vol_mult=1.0), "Baltussen et al. 2021", 20190101),
    Rule("A6", "Noise-area breakout, VWAP trailing stop (full 'Beat the Market')",
         lambda g, x: a_noise(g, x, "vwap"), "Zarattini, Aziz & Barbon (2024)", Z24),
    Rule("A7", "Noise-area breakout, stop-and-reverse at the other band (basic)",
         lambda g, x: a_noise(g, x, "band"), "Zarattini, Aziz & Barbon (2024)", Z24),
    Rule("A8", "Noise-area breakout + VWAP stop, vol-targeted 2%/day, up to 4x (as published)",
         a_noise_vt, "Zarattini, Aziz & Barbon (2024)", Z24),
    Rule("A9", "First half-hour direction -> hold 10:00 to close", lambda g, x: a_hold_from(g, x, "10:00", "10:00"),
         "intraday momentum (Gao et al. 2018 variant)", 20140801),
    Rule("A10", "First hour direction (from the open) -> hold 10:30 to close",
         lambda g, x: a_hold_from(g, x, "10:30", "10:30", from_open=True), "trend-day folklore"),
    Rule("B1", "Fade opening gaps of 0.3%+ (9:35 to close)", lambda g, x: b_gap_fade(g, x), "gap-fill folklore"),
    Rule("B2", "Fade opening gaps of 0.3%+ until the gap fills (or the close)",
         lambda g, x: b_gap_fade(g, x, to_fill=True), "gap-fill folklore", sides="levels"),
    Rule("B3", "5-min opening candle direction, stop other end, 10R target",
         lambda g, x: b_orb5_candle(g, x), "Zarattini & Aziz (2023)", 20230501, sides="levels"),
    Rule("B4", "Same, sized 1% risk per trade up to 4x (as published)",
         lambda g, x: b_orb5_candle(g, x, risk_sized=True), "Zarattini & Aziz (2023)", 20230501, sides="levels"),
    Rule("B5", "15-min opening range breakout, stop at the other side", lambda g, x: b_orb(g, x, 3),
         "Crabel (1990) ORB", sides="levels"),
    Rule("B6", "30-min opening range breakout, stop at the other side",
         lambda g, x: b_orb(g, x, g.start("10:00")), "Crabel (1990) ORB", sides="levels"),
    Rule("B7", "Fade a 0.5%+ first half-hour (10:00 to close)", b_open_fade, "opening-reversal folklore"),
    Rule("C1", "EMA 9/21 cross, always in", c_ema, "textbook"),
    Rule("C2", "MACD 12/26/9 cross, always in", c_macd, "textbook"),
    Rule("C3", "RSI(14) <30 buy / >70 sell, exit at 50", lambda g, x: c_rsi_rev(g, x), "textbook"),
    Rule("C4", "RSI(2) <10 buy / >90 sell, exit at 50", lambda g, x: c_rsi_rev(g, x, "rsi2", 10, 90),
         "Connors"),
    Rule("C5", "RSI(14) momentum: >70 buy / <30 sell, exit at 50", c_rsi_mom, "textbook"),
    Rule("C6", "Bollinger(20,2) touch -> fade back to the middle", c_bb_rev, "textbook"),
    Rule("C7", "Bollinger(20,2) breakout, exit at the middle", c_bb_break, "textbook"),
    Rule("C8", "VWAP trend: long above, short below (from 10:00)", c_vwap_trend, "day-trader staple"),
    Rule("C9", "VWAP stretch (0.5 daily-sigma) -> fade back to VWAP", c_vwap_rev, "day-trader staple"),
    Rule("C10", "Donchian 20-bar breakout, stop-and-reverse", c_donchian, "turtle-style"),
    Rule("C11", "Supertrend(10,3)", c_supertrend, "textbook"),
    Rule("C12", "Stochastic(14,3,3) cross in <20 / >80 zones", c_stoch, "textbook"),
    Rule("C13", "Keltner(20, 2 ATR) breakout, exit at the EMA", c_keltner, "textbook"),
    Rule("C14", "Heikin-Ashi trend (2 candles to switch)", c_heikin, "day-trader staple"),
    Rule("C15", "EMA 9/21 only when ADX(14) > 25", c_ema_adx, "textbook"),
    Rule("C16", "Break of yesterday's high/low -> ride to the close", lambda g, x: c_pdhl_break(g, x),
         "day-trader staple", sides="levels"),
    Rule("C17", "Inside day -> breakout of yesterday's range, stop other side",
         lambda g, x: c_pdhl_break(g, x, inside_only=True), "Crabel / Toby Crabel inside day", sides="levels"),
    Rule("C18", "Floor-pivot bounce: S1/R1 rejection -> target pivot, stop S2/R2", c_pivot, "floor-trader pivots", sides="levels"),
    Rule("C19", "NR7 day -> 30-min opening range breakout", c_nr7_orb30, "Crabel (1990) NR7", sides="levels"),
    Rule("C20", "Power hour: 14:00-15:00 direction -> ride into the close", c_power_hour, "day-trader staple"),
    Rule("C21", "Opening drive, first VWAP pullback that holds -> with the drive", c_drive_pullback,
         "day-trader staple", sides="levels"),
    Rule("D1", "FOMC day: long 10:00 to 14:00 (before the statement)",
         lambda g, x: d_open_close(g, x, cal.fomc(g.days), "10:00", "14:00"), "Lucca & Moench (JF 2015)", 20110901,
         "long"),
    Rule("D2", "FOMC day: long open to close", lambda g, x: d_open_close(g, x, cal.fomc(g.days)),
         "Lucca & Moench (JF 2015)", 20110901, "long"),
    Rule("D3", "Day before a market holiday: long open to close",
         lambda g, x: d_open_close(g, x, cal.pre_holiday(g.days)), "Ariel (1990)", None, "long"),
    Rule("D4", "Turn of month (last day + first 3): long open to close",
         lambda g, x: d_open_close(g, x, cal.turn_of_month(g.days)), "Lakonishok & Smidt; Etula et al. (2020)",
         None, "long"),
    Rule("D5", "Monthly options-expiry Friday: long open to close",
         lambda g, x: d_open_close(g, x, cal.opex(g.days)), "options-expiry folklore", None, "long"),
    Rule("D6", "Options-expiry week: long open to close every day",
         lambda g, x: d_open_close(g, x, cal.opex_week(g.days)), "Stivers & Sun (2013)", None, "long"),
    Rule("D7", "Mondays: long open to close", lambda g, x: d_open_close(g, x, cal.weekday(g.days, 0)),
         "weekday effect", None, "long"),
    Rule("D8", "Fridays: long open to close", lambda g, x: d_open_close(g, x, cal.weekday(g.days, 4)),
         "weekday effect", None, "long"),
    Rule("D9", "Day after a 1.5-sigma down day: long open to close", lambda g, x: d_after_big(g, x, -1),
         "short-term reversal", None, "long"),
    Rule("D10", "Day after a 1.5-sigma up day: long open to close", lambda g, x: d_after_big(g, x, 1),
         "short-term continuation", None, "long"),
    Rule("E1", "A1 (Gao) only in high-volatility regimes", lambda g, x: a_gao(g, x, days=_hi_vol(x)),
         "Gao et al. 2018: stronger when volatile", 20140801),
    Rule("E2", "A6 (noise area + VWAP) only in high-volatility regimes",
         lambda g, x: a_noise(g, x, "vwap", days=_hi_vol(x)), "Zarattini et al. 2024", Z24),
    Rule("E3", "B3 (5-min candle ORB) only in high-volatility regimes",
         lambda g, x: b_orb5_candle(g, x, days=_hi_vol(x)), "Zarattini & Aziz 2023", 20230501, sides="levels"),
    Rule("E4", "B1 (gap fade) only in low-volatility regimes",
         lambda g, x: b_gap_fade(g, x, days=_lo_vol(x)), "gap-fill folklore"),
]
