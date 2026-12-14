"""Round 2: event-driven and relationship ideas.

H  company news and earnings on the 150 most-traded stocks (news = Benzinga via Alpaca, overnight window
   16:00 -> 9:30 ET, only articles about <= 3 companies). Entry 10:00 on the event day (after the opening
   chaos), or at the open the day after.
I  yesterday's context: biggest losers/winners, 1-year highs; and the overnight hold in index ETFs.
J  a sector ETF stretched vs SPY during the day -> bet on the snap-back, hedged with SPY (or SH).
K  volatility: SVXY (short VIX futures) during the day.
"""
import re

import numpy as np
import pandas as pd

from .rules_etf import Rule
from .rules_xs import XRule, _ranked
from .sim import Book

EARN = re.compile(r"\b(earnings|EPS|results|revenue|sales|guidance|Q[1-4]|quarter(ly)?|beats?|miss(es)?|tops)\b", re.I)
UP = re.compile(r"\bupgrade", re.I)
DOWN = re.compile(r"\bdowngrade", re.I)


class EData:
    """XData + news flags + yesterday's numbers, all (stocks x days)."""

    def __init__(self, x, news: dict, new_high=None, checked=None):
        self.x, self.days = x, x.days
        N, D = len(x.syms), len(x.days)
        self.gap = x.o0 / x.pc - 1
        self.prev_ret = np.full((N, D), np.nan)
        self.prev_ret[:, 1:] = (x.close / x.pc - 1)[:, :-1]
        self.queried = np.zeros((N, D), bool)
        self.news = np.zeros((N, D), bool)
        self.earn = np.zeros((N, D), bool)
        self.up = np.zeros((N, D), bool)
        self.down = np.zeros((N, D), bool)
        col = {int(d): k for k, d in enumerate(x.days)}
        row = {s: i for i, s in enumerate(x.syms)}
        for (day, sym), heads in news.items():
            i, d = row.get(sym), col.get(int(day))
            if i is None or d is None or not heads:
                continue
            self.news[i, d] = True
            text = " | ".join(heads)
            self.earn[i, d] = bool(EARN.search(text))
            self.up[i, d] = bool(UP.search(text))
            self.down[i, d] = bool(DOWN.search(text))
        self.member = np.zeros((N, D), bool)
        for d, m in enumerate(x.members):
            self.member[m, d] = True
        # "no news" only counts where the news download really asked about that stock that day
        if checked is None:
            self.queried = self.member & (np.abs(np.nan_to_num(self.gap)) >= 0.01)
        else:
            for day, sym in checked:
                i, d = row.get(sym), col.get(int(day))
                if i is not None and d is not None:
                    self.queried[i, d] = True
            self.queried &= self.member
        self.new_high = np.zeros((N, D), bool) if new_high is None else new_high

    def members(self, d):
        return self.x.members[d]


def wanted_news(x, min_gap=0.01) -> dict:
    """{day: [symbols]} to ask the news API about: members that gapped 1%+ at the open."""
    gap = x.o0 / x.pc - 1
    out = {}
    for d, m in enumerate(x.members):
        hit = [x.syms[i] for i in m if np.isfinite(gap[i, d]) and abs(gap[i, d]) >= min_gap]
        if hit:
            out[int(x.days[d])] = hit
    return out


def new_high_flags(daily: pd.DataFrame, x, lookback=252) -> np.ndarray:
    """(stocks x days): yesterday's close was the highest close of the past year (known before the open)."""
    out = np.zeros((len(x.syms), len(x.days)), bool)
    if daily is None or daily.empty:
        return out
    sub = daily[daily["symbol"].astype(str).isin(set(x.syms))]
    px = sub.assign(symbol=sub["symbol"].astype(str)).pivot_table(index="day", columns="symbol", values="close",
                                                                   aggfunc="last").sort_index()
    prior_hi = px.shift(1).rolling(lookback - 1, min_periods=200).max()
    flag = (px > prior_hi).shift(1)                     # yesterday closed ABOVE every close of the prior year
    flag = flag.reindex(index=[int(d) for d in x.days]).reindex(columns=x.syms)
    return flag.fillna(False).to_numpy(bool).T


def _window(x, window):
    return (x.o10, x.close) if window == "day" else (x.o0, x.close)


def _events(e: EData, mask, side, window="day", min_div=5, long_only=False):
    """Trade every flagged stock that day, equal weight (each 1/max(n, min_div) of capital)."""
    x = e.x
    ent, ex = _window(x, window)
    b, hedge = Book(), np.zeros(len(x.days))
    sd = np.broadcast_to(side, mask.shape)
    for d in range(len(x.days)):
        idx = np.where(mask[:, d] & e.member[:, d] & np.isfinite(ent[:, d]) & np.isfinite(ex[:, d]))[0]
        if long_only:
            idx = idx[sd[idx, d] > 0]
        idx = idx[sd[idx, d] != 0]
        if not len(idx):
            continue
        w = 1.0 / max(len(idx), min_div)
        for i in idx:
            b.add(d, int(sd[i, d]), ent[i, d], ex[i, d], w)
        if long_only:
            mem = e.members(d)
            hedge[d] = len(idx) * w * np.nanmean(ex[mem, d] / ent[mem, d] - 1)
    return b, hedge


def _gap_side(e):
    return np.sign(np.nan_to_num(e.gap)).astype(int)


def _big(e, thr):
    return np.abs(np.nan_to_num(e.gap)) >= thr


def _yesterday(a):
    out = np.zeros_like(a)
    out[:, 1:] = a[:, :-1]
    return out


EVENT_RULES: list[XRule] = [
    XRule("H1", "Gap 2%+ WITH company news -> trade the gap's direction 10:00 to close",
          lambda e: _events(e, _big(e, .02) & e.news, _gap_side(e)), "Chan (2003); news momentum", None, "ls"),
    XRule("H2", "Same, long side only (up-gaps with news)",
          lambda e: _events(e, _big(e, .02) & e.news, _gap_side(e), long_only=True), "Chan (2003)", None, "long"),
    XRule("H3", "Gap 2%+ with NO news -> fade it 10:00 to close",
          lambda e: _events(e, _big(e, .02) & e.queried & ~e.news, -_gap_side(e)), "Chan (2003): no-news reversal",
          None, "ls"),
    XRule("H4", "No-news gap DOWN 2%+ -> buy 10:00 to close",
          lambda e: _events(e, _big(e, .02) & e.queried & ~e.news, -_gap_side(e), long_only=True),
          "Chan (2003)", None, "long"),
    XRule("H5", "Earnings gap UP 2%+ -> buy 10:00 to close",
          lambda e: _events(e, _big(e, .02) & e.earn, _gap_side(e), long_only=True), "earnings momentum", None,
          "long"),
    XRule("H6", "Earnings gap 2%+ either way -> trade with it 10:00 to close",
          lambda e: _events(e, _big(e, .02) & e.earn, _gap_side(e)), "earnings momentum", None, "ls"),
    XRule("H7", "Day AFTER an earnings gap 2%+ -> trade its direction open to close",
          lambda e: _events(e, _yesterday(_big(e, .02) & e.earn), _yesterday(_gap_side(e)), "open"),
          "post-earnings drift (Bernard & Thomas 1989), day 2", None, "ls"),
    XRule("H8", "Day after an earnings gap UP -> buy open to close",
          lambda e: _events(e, _yesterday(_big(e, .02) & e.earn), _yesterday(_gap_side(e)), "open", long_only=True),
          "post-earnings drift, day 2", None, "long"),
    XRule("H9", "Analyst upgrade overnight (gap 1%+) -> buy 10:00 to close",
          lambda e: _events(e, e.up & ~e.down, 1, long_only=True), "Womack (1996)", None, "long"),
    XRule("H10", "Long upgrades / short downgrades 10:00 to close",
          lambda e: _events(e, e.up ^ e.down, np.where(e.up, 1, -1)), "Womack (1996)", None, "ls"),
    XRule("H11", "Earnings day with a 1%+ gap -> long 10:00 to close (earnings premium)",
          lambda e: _events(e, e.earn, 1, long_only=True), "Frazzini & Lamont: earnings announcement premium",
          None, "long"),
    XRule("I1", "Yesterday's 10 biggest losers -> buy at the open, out at the close",
          lambda e: _ranked_open(e, top=False), "short-term reversal (Jegadeesh 1990), intraday part", None,
          "long"),
    XRule("I2", "Yesterday's 10 biggest winners -> buy at the open, out at the close",
          lambda e: _ranked_open(e, top=True), "day-2 continuation", None, "long"),
    XRule("I3", "Closed at a 1-year high yesterday -> buy open to close",
          lambda e: _events(e, e.new_high, 1, "open", min_div=10, long_only=True), "George & Hwang (2004)", None,
          "long"),
]


def _ranked_open(e, top):
    x = e.x

    class _V:                                   # _ranked with the open-to-close window
        days, members = x.days, x.members
        o1530, o10, close = x.o0, x.o0, x.close
    return _ranked(_V, e.prev_ret, "day", top=top)


# ------------------------------------------------------------------ ETF rules (run through etf_hyps)
def i_overnight(g, x):
    b = Book()
    for d in x.active:
        b.add(d, 1, g.prev_close[d], g.o[d, 0], t=0)
    return b


def make_vol_rules(spy, spy_ctx):
    """SVXY rules; conditions read from SPY by date."""
    day_pos = {int(d): k for k, d in enumerate(spy.days)}

    def spy_flag(g, fn):
        out = np.zeros(len(g.days), bool)
        for k, d in enumerate(g.days):
            j = day_pos.get(int(d))
            if j is not None:
                out[k] = bool(fn(j))
        return out

    def k1(g, x):
        b = Book()
        for d in x.active:
            b.add(d, 1, g.o[d, 0], g.c[d, g.S - 1], t=0)
        return b

    def k2(g, x):
        m = spy_flag(g, lambda j: spy_ctx.prev_ret[j] < -1.5 * spy_ctx.sigma[j])
        b = Book()
        for d in x.days_where(m):
            b.add(d, 1, g.o[d, 0], g.c[d, g.S - 1], t=0)
        return b

    def k3(g, x):
        e10 = spy.end("10:00")
        m = spy_flag(g, lambda j: spy.c[j, e10] > spy.prev_close[j])
        b, s10 = Book(), g.start("10:00")
        for d in x.days_where(m):
            b.add(d, 1, g.o[d, s10], g.c[d, g.S - 1], t=s10)
        return b

    return [
        Rule("K1", "Short volatility in the day: long SVXY open to close, every day", k1,
             "intraday volatility risk premium", None, "long"),
        Rule("K2", "Long SVXY open to close the day after a 1.5-sigma SPY drop (vol crush)", k2,
             "volatility mean reversion", None, "long"),
        Rule("K3", "Long SVXY 10:00 to close when SPY is up at 10:00", k3, "volatility + intraday momentum", None,
             "long"),
    ]


OVERNIGHT = Rule("I4", "Overnight hold: index ETFs bought at the close, sold at the next open (not a day trade)",
                 i_overnight, "Lou, Polk & Skouras (2019); Boyarchenko et al. 'overnight drift' (2023)", None, "long")


# ------------------------------------------------------------------ J: sector vs SPY snap-back
def sector_pairs(grids: dict, sectors, cal, at="15:00", flip=False, mult=1.0, cost=None, z_lim=2.0):
    """Each sector: residual = sector move since the open minus SPY's, at `at`. If it's 2+ standard
    deviations (prior 20 days, same time) below, buy the sector and short SPY (or buy SH) until the close;
    above: the reverse. Pair legs 50/50. Daily P&L = average over the sectors."""
    spy = grids["SPY"]
    pos = {int(d): k for k, d in enumerate(spy.days)}
    D = len(cal)
    cal_pos = {int(d): k for k, d in enumerate(cal)}
    daily = np.zeros(D)
    trades, tdays = [], []
    have = [s for s in sectors if s in grids]
    if not have:
        return daily, np.zeros(0), np.zeros(0, int)
    for s in have:
        g = grids[s]
        T, E = g.end(at), g.start(at)
        resid = np.full(len(g.days), np.nan)
        for k, day in enumerate(g.days):
            j = pos.get(int(day))
            if j is None or not (g.ok[k] and spy.ok[j]):
                continue
            resid[k] = (g.c[k, T] / g.o[k, 0] - 1) - (spy.c[j, T] / spy.o[j, 0] - 1)
        sd = pd.Series(resid).rolling(20, min_periods=15).std().shift(1).to_numpy()
        for k, day in enumerate(g.days):
            if not np.isfinite(resid[k]) or not np.isfinite(sd[k]) or sd[k] <= 0:
                continue
            z = resid[k] / sd[k]
            if abs(z) < z_lim:
                continue
            side = -1 if z > 0 else 1
            if flip:
                side = -side
            j = pos[int(day)]
            r_s = g.c[k, g.S - 1] / g.o[k, E] - 1
            r_m = spy.c[j, spy.S - 1] / spy.o[j, E] - 1
            c_s, c_m = cost(s) * mult, cost("SPY") * mult
            pnl = 0.5 * (side * r_s - 2 * c_s) + 0.5 * (-side * r_m - 2 * c_m)
            ci = cal_pos.get(int(day))
            if ci is None:
                continue
            daily[ci] += pnl / len(have)
            trades.append(pnl)
            tdays.append(ci)
    return daily, np.array(trades), np.array(tdays, int)
