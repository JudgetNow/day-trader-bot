"""Edge search: the grid is right, fills are honest, nothing peeks at the future, the statistics are
right, a planted edge is found and pure noise is not called an edge."""
import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from edge_synth import make_bars                                             # noqa: E402

from bot.edge import calendar as cal                                          # noqa: E402
from bot.edge import stats as st                                              # noqa: E402
from bot.edge.fetch import load_bars, pick_universe, save_bars               # noqa: E402
from bot.edge.grid import build_grid, slot_end, slot_start                    # noqa: E402
from bot.edge.rules_crypto import CRULES, build_hour_grid                     # noqa: E402
from bot.edge.rules_etf import RULES, Ctx, a_gao, a_noise                    # noqa: E402
from bot.edge.rules_xs import XRULES, XData                                  # noqa: E402
from bot.edge.run import crypto_hyps, decide, etf_hyps, render, xs_hyps      # noqa: E402
from bot.edge.sim import LIMIT_THROUGH, STOP_SLIP, Book, run_machine, walk   # noqa: E402

CORE = ["SPY", "QQQ", "IWM", "DIA"]


# ------------------------------------------------------------------ grid
def test_slot_math():
    assert slot_start("09:30", 5) == 0 and slot_end("10:00", 5) == 5 and slot_start("15:30", 5) == 72
    assert slot_end("10:00", 30) == 0 and slot_start("15:30", 30) == 12
    with pytest.raises(ValueError):
        slot_start("09:32", 5)


def _short(seed=1, **kw):
    return make_bars(seed=seed, start=date(2021, 6, 1), end=date(2021, 7, 15), steps_per_min=2, **kw)


def test_grid_shape_half_days_and_gaps():
    df = _short(drop_bar_prob=0.05)
    g = build_grid("X", df, 5)
    assert g.S == 78
    jul3 = np.where(g.days == 20210702)[0]           # 2021-07-02 is a Friday, not a half day here
    half = np.where(g.days == 20210703)[0]
    assert len(jul3) == 1 and len(half) == 0         # 07-03 is a Saturday in 2021: not in the data
    assert g.ok.sum() >= len(g.days) - 1
    # filled gaps are flat at the last price and carry no volume
    miss = ~g.valid
    assert miss.any()
    d, s = np.argwhere(miss & (np.arange(78) > 0))[0]
    assert g.o[d, s] == g.h[d, s] == g.l[d, s] == g.c[d, s] == g.c[d, s - 1] and g.v[d, s] == 0
    # prev_close is yesterday's last real close
    assert g.prev_close[1] == g.c[0, g.last[0]]


def test_grid_marks_half_days_unusable_and_holes():
    df = make_bars(seed=2, start=date(2019, 7, 1), end=date(2019, 7, 10), steps_per_min=2)
    g = build_grid("X", df, 5)
    i = np.where(g.days == 20190703)[0][0]
    assert g.half[i] and not g.ok[i] and g.last[i] == 41
    df2 = df[(df.index < "2019-07-02") | (df.index > "2019-07-09")]          # a week-long hole
    g2 = build_grid("X", df2, 5)
    assert np.isnan(g2.prev_close[np.where(g2.days == 20190709)[0][0]])
    assert np.isfinite(g2.prev_close[np.where(g2.days == 20190710)[0][0]])


def test_early_close_with_after_hours_bars_is_cut_at_1pm():
    df = make_bars(seed=2, start=date(2019, 7, 1), end=date(2019, 7, 10), steps_per_min=2)
    ny = df.index.tz_convert("America/New_York")
    day = ny.date == date(2019, 7, 3)
    last_close = df[day]["close"].iloc[-1]
    ah_idx = pd.date_range("2019-07-03 13:00", "2019-07-03 15:55", freq="5min", tz="America/New_York")
    ah = pd.DataFrame({"open": last_close * 1.01, "high": last_close * 1.011, "low": last_close * 1.009,
                       "close": last_close * 1.01, "volume": 50.0, "vwap": last_close * 1.01},
                      index=ah_idx.tz_convert("UTC"))
    g = build_grid("X", pd.concat([df, ah]).sort_index(), 5)
    i = np.where(g.days == 20190703)[0][0]
    assert g.half[i] and not g.ok[i] and g.last[i] == 41
    assert g.day_close[i] == pytest.approx(last_close)                   # not the after-hours price
    assert g.prev_close[i + 1] == pytest.approx(last_close)
    assert g.ok[i - 1] and g.ok[i + 1]                                   # normal days untouched


def test_session_vwap():
    g = build_grid("X", _short(), 5)
    d = 3
    want = np.cumsum(g.vw[d] * g.v[d]) / np.cumsum(g.v[d])
    assert np.allclose(g.vwap[d], want)


# ------------------------------------------------------------------ fills
O = np.array([100.0, 100.0, 100.0, 100.0])
H = np.array([100.5, 100.5, 102.0, 100.0])
Lo = np.array([99.5, 98.5, 99.0, 100.0])
C = np.array([100.0, 100.0, 101.0, 100.0])


def test_walk_stop_target_and_close():
    assert walk(O, H, Lo, C, 1, 1, stop=99.0) == pytest.approx(99.0 * (1 - STOP_SLIP))
    assert walk(O, H, Lo, C, 1, 2, target=101.5) == 101.5                     # traded through by 0.5
    assert walk(O, H, Lo, C, 1, 2, target=102.0) == C[-1]                     # only touched: no fill
    assert walk(O, H, Lo, C, -1, 0, stop=101.9) == pytest.approx(101.9 * (1 + STOP_SLIP))
    assert walk(O, H, Lo, C, 1, 0) == C[-1]


def test_walk_gap_through_stop_fills_at_open():
    o = np.array([100.0, 97.0]); h = np.array([100.2, 97.5]); l = np.array([99.8, 96.5]); c = np.array([100.0, 97.0])
    assert walk(o, h, l, c, 1, 0, stop=99.0) == pytest.approx(97.0 * (1 - STOP_SLIP))


def test_walk_stop_wins_when_both_hit():
    o = np.array([100.0]); h = np.array([103.0]); l = np.array([97.0]); c = np.array([100.0])
    assert walk(o, h, l, c, 1, 0, stop=98.0, target=102.0) < 100


class _G:
    def __init__(self, o, c):
        self.o, self.c = np.array([o], float), np.array([c], float)
        self.S = len(o)


def test_machine_enters_next_open_and_is_flat_at_close():
    g = _G([10, 11, 12, 13, 14], [10.5, 11.5, 12.5, 13.5, 14.5])
    F = np.zeros((1, 5), bool)
    el = F.copy(); el[0, 1] = True
    b = run_machine(g, [0], el, F, F, F, first=0, last_entry=3)
    assert (b.side, b.entry, b.exit) == ([1], [12.0], [14.5])


def test_machine_reverses_and_respects_last_entry():
    g = _G([10, 11, 12, 13, 14], [10, 11, 12, 13, 14])
    F = np.zeros((1, 5), bool)
    el = F.copy(); el[0, 0] = True
    es = F.copy(); es[0, 2] = True
    b = run_machine(g, [0], el, es, F, F, first=0, last_entry=1, reverse=True)
    assert b.side == [1] and b.entry == [11.0] and b.exit == [13.0]          # reversal blocked after last_entry
    b = run_machine(g, [0], el, es, F, F, first=0, last_entry=3, reverse=True)
    assert b.side == [1, -1] and b.exit[0] == b.entry[1] == 13.0


def test_book_costs_and_flip():
    b = Book()
    b.add(0, 1, 100, 101)
    b.add(0, -1, 100, 101, w=2)
    r = b.returns(0.0001)
    assert r[0] == pytest.approx(0.01 - 0.0002) and r[1] == pytest.approx(2 * (-0.01 - 0.0002))
    f = b.returns(0.0001, flip=True)
    assert f[0] == pytest.approx(-0.01 - 0.0002)
    pnl, n = b.daily(2, 0.0001)
    assert n[0] == 2 and pnl[0] == pytest.approx(r.sum()) and pnl[1] == 0


# ------------------------------------------------------------------ rules: exactness and no look-ahead
@pytest.fixture(scope="module")
def year_grid():
    return build_grid("SPY", make_bars(seed=5, start=date(2019, 1, 2), end=date(2020, 3, 31), steps_per_min=6), 5)


def test_gao_trades_last_half_hour_in_first_half_hour_direction(year_grid):
    g = year_grid
    x = Ctx(g)
    b = a_gao(g, x)
    d = b.d[10]
    fh = g.c[d, 5] / g.prev_close[d] - 1
    assert b.side[10] == np.sign(fh) and b.entry[10] == g.o[d, 72] and b.exit[10] == g.c[d, 77]


def test_noise_area_boundaries_match_the_paper(year_grid):
    g = year_grid
    x = Ctx(g)
    okd = np.where(g.ok)[0]
    d = okd[30]
    prev14 = okd[(okd < d)][-14:]
    s = g.end("11:00")
    sigma = np.mean(np.abs(g.c[prev14, s] / g.o[prev14, 0] - 1))
    assert x.noise[d, s] == pytest.approx(sigma)
    # every trade enters at a decision time's next open and the side matches the band break
    b = a_noise(g, x, "band")
    assert len(b) > 50
    dec_opens = {(dd, round(g.o[dd, s2 + 1], 8)) for dd in set(b.d) for s2 in x.dec}
    assert all((dd, round(e, 8)) in dec_opens for dd, e in zip(b.d, b.entry))


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.id)
def test_no_rule_uses_future_days(rule, year_grid):
    """Replace everything after a cut-off day with different random prices: every trade on or before the
    cut-off must be identical."""
    g1 = year_grid
    df_a = make_bars(seed=5, start=date(2019, 1, 2), end=date(2020, 3, 31), steps_per_min=6)
    df_b = make_bars(seed=99, start=date(2019, 1, 2), end=date(2020, 3, 31), steps_per_min=6)
    cut = pd.Timestamp("2020-01-15", tz="UTC")
    g2 = build_grid("SPY", pd.concat([df_a[df_a.index < cut], df_b[df_b.index >= cut] * 1.07]), 5)
    cut_day = 20200114
    t1 = [(d, s, e, x) for d, s, e, x in zip(*_cols(rule.fn(g1, Ctx(g1)))) if g1.days[d] <= cut_day]
    t2 = [(d, s, e, x) for d, s, e, x in zip(*_cols(rule.fn(g2, Ctx(g2)))) if g2.days[d] <= cut_day]
    assert t1 == t2


def _cols(b):
    return b.d, b.side, [round(v, 9) for v in b.entry], [round(v, 9) for v in b.exit]


def _rewrite_after(g, d, T, seed):
    """Same grid, but day d's bars after slot T replaced by a different random path."""
    import copy
    g2 = copy.deepcopy(g)
    rng = np.random.default_rng(seed)
    p = g2.c[d, T]
    for j in range(T + 1, g2.S):
        o = p
        p = o * np.exp(rng.normal(0, 0.003))
        g2.o[d, j], g2.c[d, j] = o, p
        g2.h[d, j], g2.l[d, j] = max(o, p) * 1.001, min(o, p) * 0.999
        g2.vw[d, j], g2.v[d, j] = (o + p) / 2, 1e4 * rng.random()
    g2.__post_init__()
    return g2


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.id)
def test_no_rule_uses_later_bars_of_the_same_day(rule, year_grid):
    """Rewrite each test day after 14:00: every trade that entered by 14:00 must be unchanged."""
    g1 = year_grid
    T = g1.end("14:00")
    okd = np.where(g1.ok)[0]
    b1 = rule.fn(g1, Ctx(g1))
    for n, d in enumerate(okd[260:300:4]):
        g2 = _rewrite_after(g1, d, T, seed=n)
        b2 = rule.fn(g2, Ctx(g2))
        early = lambda b: sorted((s, round(e, 9), t) for dd, s, e, t in zip(b.d, b.side, b.entry, b.t)
                                 if dd == d and 0 <= t <= T)
        assert early(b1) == early(b2), (rule.id, d)
    assert all(t >= 0 for t in b1.t)                     # every rule records when it entered


# ------------------------------------------------------------------ calendar
def test_calendar_flags():
    days = np.array([20240628, 20240701, 20240702, 20240703, 20240705, 20240708, 20240719, 20240731,
                     20240801, 20240802, 20240805, 20240806])
    assert list(cal.pre_holiday(days)) == [False, False, False, True] + [False] * 8
    tom = cal.turn_of_month(days)
    assert tom[0] is np.True_ or tom[0]          # Jun 28 = last trading day of June (Jul 1 in data)
    assert tom[1] and tom[2] and tom[3] and not tom[4]
    assert tom[7] and tom[8] and tom[9] and tom[10] and not tom[11]
    assert cal.opex(days)[6] and cal.fomc(days)[7]
    assert cal.third_friday(2024, 7) == date(2024, 7, 19)


def test_opex_moves_to_thursday_on_good_friday():
    days = np.array([20190417, 20190418, 20190422])
    assert list(cal.opex(days)) == [False, True, False]


# ------------------------------------------------------------------ statistics
def test_nw_t_close_to_plain_t_for_independent_days():
    x = np.random.default_rng(0).normal(0.001, 0.01, 5000)
    plain = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    assert st.nw_t(x) == pytest.approx(plain, rel=0.1)


def test_nw_t_is_more_cautious_for_runs():
    rng = np.random.default_rng(1)
    e = rng.normal(0, 0.01, 3000)
    x = 0.0005 + np.convolve(e, np.ones(5) / 5, mode="same")       # strongly autocorrelated
    plain = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    assert st.nw_t(x) < 0.7 * plain


def test_holm():
    assert st.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert st.holm([]) == []


def test_verdict_needs_everything():
    good = {"t": 3.0, "mean_bp": 2.0, "h1_bp": 1.0, "h2_bp": 3.0, "days": 1000}
    assert st.verdict(good, good, 0.01, {"mean_bp": 1.0})[0]
    assert not st.verdict(good, good, 0.2, {"mean_bp": 1.0})[0]
    assert not st.verdict(good, {**good, "h1_bp": -1.0}, 0.01, {"mean_bp": 1.0})[0]
    assert not st.verdict(good, good, 0.01, {"mean_bp": -0.1})[0]
    assert st.verdict(good, {**good, "days": 5}, 0.01, {"mean_bp": 1.0})[1] == "not enough holdout data"


# ------------------------------------------------------------------ end to end: planted edge vs noise
def _etf_world(plant=None, seed=0):
    grids, ctxs = {}, {}
    for i, sym in enumerate(CORE):
        g = build_grid(sym, make_bars(seed=seed * 10 + i, plant=plant, k=0.0003, steps_per_min=4), 5)
        grids[sym], ctxs[sym] = g, Ctx(g)
    return grids, ctxs


@pytest.fixture(scope="module")
def planted():
    grids, ctxs = _etf_world(plant="gao", seed=1)
    rules = [r for r in RULES if r.id in ("A1", "A3", "A9", "B1", "B5", "C1", "D7", "E1")]
    hyps = etf_hyps(grids, ctxs, CORE, grids["SPY"].days, rules=rules, log=lambda s: None)
    return hyps, decide(hyps)


def test_planted_intraday_momentum_is_found(planted):
    hyps, cands = planted
    a1 = next(h for h in hyps if h.id == "A1")
    assert a1.pick == "base" and a1.edge, (a1.dev, a1.hold, a1.holm_p, a1.why)
    assert a1.hold["mean_bp"] > 1.0


def test_ideas_without_the_effect_are_not_called_edges(planted):
    hyps, cands = planted
    others = [h.id for h in hyps if h.edge and h.id not in ("A1", "E1")]
    assert others == []


def test_report_renders(planted):
    hyps, cands = planted
    text = render(hyps, cands, {"version": "t", "data": ["synthetic"]})
    assert "VERDICT" in text and "A1" in text and "ALL IDEAS" in text


# ------------------------------------------------------------------ large caps
def _xs_world(n=40, plant_rev=0.0, seed=0):
    """n random-walk stocks (30-min bars, 2016-2023) where, if plant_rev, the day's biggest losers by
    15:00 bounce in the last half-hour."""
    rng = np.random.default_rng(seed)
    frames = {}
    for i in range(n):
        frames[f"S{i:02d}"] = make_bars(seed=1000 + seed * 100 + i, start=date(2016, 1, 4), end=date(2023, 6, 30),
                                        minutes=30, steps_per_min=1, daily_vol=0.02, gap_vol=0.01)
    grids = {s: build_grid(s, df, 30) for s, df in frames.items()}
    if plant_rev:
        days = grids["S00"].days
        for d in range(1, len(days)):
            rod = {s: g.c[d, 10] / g.prev_close[d] - 1 for s, g in grids.items() if g.ok[d]}
            losers = sorted(rod, key=rod.get)[:10]
            for s in losers:
                g = grids[s]
                g.c[d, 12] *= 1 + plant_rev
                g.h[d, 12] = max(g.h[d, 12], g.c[d, 12])
        for g in grids.values():
            g.__post_init__()
    members = {int(day): list(grids) for day in grids["S00"].days}
    return grids, members


def test_xs_planted_reversal_found_and_hedged_vs_universe():
    grids, members = _xs_world(plant_rev=0.004)
    x = XData(grids["S00"].days, members)
    for s, g in grids.items():
        x.add(s, g)
    x.finish()
    hyps = xs_hyps(x, rules=[r for r in XRULES if r.id in ("F1", "F3", "F7")], log=lambda s: None)
    decide(hyps)
    f1 = next(h for h in hyps if h.id == "F1")
    assert f1.dev["t"] > 3 and f1.hold["mean_bp"] > 10 and f1.edge
    assert f1.bench_bp > 0                     # the hedge removed the universe's share of the bump


def test_xs_noise_is_not_an_edge():
    grids, members = _xs_world(plant_rev=0.0, seed=3)
    x = XData(grids["S00"].days, members)
    for s, g in grids.items():
        x.add(s, g)
    x.finish()
    hyps = xs_hyps(x, log=lambda s: None)
    decide(hyps)
    assert not any(h.edge for h in hyps), [(h.id, h.dev["t"], h.hold["t"]) for h in hyps]


def test_xs_data_matches_grids():
    grids, members = _xs_world(n=12)
    x = XData(grids["S00"].days, members)
    for s, g in grids.items():
        x.add(s, g)
    x.finish()
    g, d = grids["S03"], 40
    i = x.syms.index("S03")
    assert x.c10[i, d] == pytest.approx(g.c[d, 0]) and x.o1530[i, d] == pytest.approx(g.o[d, 12])
    o, h, l, c = x.bar(i, d)
    assert np.allclose(o, g.o[d]) and np.allclose(c, g.c[d], rtol=1e-6)


def test_universe_uses_only_prior_days():
    days = [20160104 + k for k in range(0, 28)]
    rows = []
    for k, d in enumerate(days):
        rows.append(("BIG", d, 10.0, 1e6))
        rows.append(("RISER", d, 10.0, 1e3 if k < 25 else 1e9))           # explodes on day 25
        rows.append(("CHEAP", d, 2.0, 1e9))
    df = pd.DataFrame(rows, columns=["symbol", "day", "close", "volume"])
    for frame in (df, df.assign(symbol=df["symbol"].astype("category"))):
        members, span = pick_universe(frame, top=1, lookback=20)
        assert [str(s) for s in members[days[25]]] == ["BIG"]              # can't know today's volume yet
        assert [str(s) for s in members[days[27]]] == ["BIG"]              # 2 huge days don't move a median
        assert "CHEAP" not in span                                         # under $5


# ------------------------------------------------------------------ crypto + storage
def test_crypto_grid_and_rules():
    idx = pd.date_range("2022-01-01", periods=24 * 400, freq="h", tz="UTC")
    rng = np.random.default_rng(4)
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, len(idx))))
    df = pd.DataFrame({"open": np.r_[100, p[:-1]], "close": p}, index=idx)
    hg = build_hour_grid("BTC/USD", df)
    assert hg.ok.sum() == 400
    hyps = crypto_hyps({"BTC/USD": hg})
    assert len(hyps) == len(CRULES)
    decide(hyps)
    g3 = next(h for h in hyps if h.id == "G3")
    assert g3.v["base"].trades.mean() < 0                                 # 40 bp round trip on noise


def test_bar_cache_round_trip(tmp_path):
    df = _short().iloc[:500]
    path = str(tmp_path / "x.npz")
    save_bars(path, df)
    back = load_bars(path)
    assert (back.index == df.index).all()
    assert np.allclose(back["close"], df["close"], rtol=1e-6)
