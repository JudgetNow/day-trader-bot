"""Textbook indicators on a continuous bar series (regular-hours bars of every day, in order).

Each takes 1-D numpy arrays and returns arrays of the same length; value i uses bars 0..i only.
"""
import numpy as np
import pandas as pd


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy(copy=True)


def wilder(x, n):
    return pd.Series(x).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy(copy=True)


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up, dn = wilder(np.clip(d, 0, None), n), wilder(np.clip(-d, 0, None), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = up / dn
        out = 100.0 - 100.0 / (1.0 + rs)
    out = np.where(dn == 0, np.where(up == 0, 50.0, 100.0), out)
    out[: n] = np.nan
    return out


def true_range(h, l, c):
    pc = np.r_[c[0], c[:-1]]
    return np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])


def atr(h, l, c, n):
    return wilder(true_range(h, l, c), n)


def bollinger(c, n=20, k=2.0):
    s = pd.Series(c)
    mid = s.rolling(n).mean().to_numpy(copy=True)
    sd = s.rolling(n).std(ddof=0).to_numpy(copy=True)
    return mid - k * sd, mid, mid + k * sd


def macd(c, fast=12, slow=26, sig=9):
    m = ema(c, fast) - ema(c, slow)
    return m, ema(m, sig)


def donchian(h, l, n=20):
    """Highest high / lowest low of the n bars BEFORE bar i."""
    hh = pd.Series(h).rolling(n).max().shift(1).to_numpy(copy=True)
    ll = pd.Series(l).rolling(n).min().shift(1).to_numpy(copy=True)
    return hh, ll


def stochastic(h, l, c, n=14, k_smooth=3, d_smooth=3):
    hh = pd.Series(h).rolling(n).max()
    ll = pd.Series(l).rolling(n).min()
    rng = (hh - ll).replace(0, np.nan)
    raw = 100 * (pd.Series(c) - ll) / rng
    k = raw.rolling(k_smooth).mean()
    d = k.rolling(d_smooth).mean()
    return k.to_numpy(copy=True), d.to_numpy(copy=True)


def supertrend(h, l, c, n=10, mult=3.0):
    """+1 up-trend / -1 down-trend, standard band-ratchet definition."""
    a = atr(h, l, c, n)
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * a, hl2 - mult * a
    N = len(c)
    fu, fl = ub.copy(), lb.copy()
    trend = np.ones(N)
    for i in range(1, N):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if trend[i - 1] > 0:
            trend[i] = -1.0 if c[i] < fl[i] else 1.0
        else:
            trend[i] = 1.0 if c[i] > fu[i] else -1.0
    trend[:n] = np.nan
    return trend


def heikin_ashi_color(o, h, l, c):
    """+1 green / -1 red Heikin-Ashi candles."""
    hc = (o + h + l + c) / 4.0
    ho = np.empty_like(hc)
    ho[0] = (o[0] + c[0]) / 2.0
    for i in range(1, len(c)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2.0
    return np.sign(hc - ho)


def adx(h, l, c, n=14):
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = wilder(true_range(h, l, c), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = 100 * wilder(pdm, n) / tr
        mdi = 100 * wilder(mdm, n) / tr
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    out = wilder(np.nan_to_num(dx), n)
    out[: 2 * n] = np.nan
    return out


def series(g):
    """The grid's regular-hours bars as one continuous series (skips the empty tail of early-close days).
    Returns (mask (D,S), o, h, l, c) where the 1-D arrays follow the mask in row order."""
    S = g.S
    mask = np.arange(S)[None, :] <= g.last[:, None]
    return mask, g.o[mask], g.h[mask], g.l[mask], g.c[mask]


def to_grid(mask, x):
    out = np.full(mask.shape, np.nan)
    out[mask] = x
    return out
