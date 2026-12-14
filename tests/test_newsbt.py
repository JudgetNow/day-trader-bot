"""News-strategy backtest: the entry follows the bot's own rules, exits are honest, nothing peeks ahead."""
import numpy as np
import pandas as pd
import pytest

from bot.newsbt import CURRENT, VARIANTS, Setup, find_entry, report, run_exit, stats
from bot.smallcap.config import SCConfig

PM, REG = 330, 390


def bars(reg_prices, pm_price=None, vol=80_000.0):
    pm_price = pm_price if pm_price is not None else reg_prices[0]
    c = np.array([pm_price] * PM + list(reg_prices), float)
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2026-11-02 04:00", periods=len(c), freq="1min", tz="America/New_York")
    v = np.full(len(c), vol)
    v[:PM] = 100
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999,
                         "close": c, "volume": v}, index=idx)


def classic_runner():
    """+20% gap, spike to 2.60, dip to 2.45 (~6%), bounce, then a steady climb."""
    reg = [2.40, 2.50, 2.60, 2.55, 2.50, 2.45, 2.46, 2.50] + list(np.linspace(2.52, 3.20, 60)) + [3.20] * (REG - 68)
    return bars(reg, pm_price=2.40)


def test_pullback_entry_waits_for_the_dip_and_bounce():
    cfg = SCConfig()
    s = find_entry(classic_runner(), PM, PM, prev_close=2.0, avg_vol=1_000_000, mode="pullback", cfg=cfg)
    assert s is not None
    assert s.entry_idx == PM + 8                                 # bought the bar after 2.50 (1.5%+ off the 2.45 low)
    assert s.stop <= 2.50 * 0.96 + 1e-9                          # at least 4% under the decision price
    imm = find_entry(classic_runner(), PM, PM, 2.0, 1_000_000, "immediate", cfg)
    assert imm.entry_idx == PM + 1                               # buy at once: next bar


def test_no_trade_when_the_stock_isnt_up_8_percent_or_the_move_failed():
    cfg = SCConfig()
    flat = bars([2.10] * REG)                                    # only +5%
    assert find_entry(flat, PM, PM, 2.0, 1_000_000, "pullback", cfg) is None
    crash = [2.40, 2.60, 2.40, 2.20, 2.10] + [2.10] * (REG - 5)  # fell 19% off the high: abandon
    assert find_entry(bars(crash), PM, PM, 2.0, 1_000_000, "pullback", cfg) is None


def test_parked_news_is_rechecked_until_it_qualifies():
    reg = [2.05] * 10 + [2.40, 2.50, 2.60, 2.55, 2.50, 2.45, 2.46, 2.50] + [2.6] * (REG - 18)
    cfg = SCConfig()
    assert find_entry(bars(reg), PM + 2, PM + 2, 2.0, 1_000_000, "immediate", cfg) is None     # one look: not yet
    s = find_entry(bars(reg), PM + 2, PM + 20, 2.0, 1_000_000, "immediate", cfg)              # rechecked to 9:50
    assert s is not None and s.entry_idx == PM + 11


def test_exits_stop_target_trail_time_and_costs():
    cfg = SCConfig()
    m1 = classic_runner()
    s = Setup(PM + 8, 2.50, 2.40)                                 # entry = open of that bar
    entry = m1["open"].iloc[PM + 8]
    t2 = run_exit(m1, s, 30, 2.0, False, cfg)
    assert t2["exit"] == "target" and t2["r"] == pytest.approx(((entry + 2 * (entry - 2.40)) / entry - 1 - 0.005) * entry / (entry - 2.40))
    tm = run_exit(m1, s, 5, None, False, cfg)
    assert tm["exit"] == "time"
    down = bars([2.50] * 10 + [2.30] * (REG - 10))
    st = run_exit(down, Setup(PM + 2, 2.50, 2.40), 30, 2.0, True, cfg)
    assert st["exit"] == "stop" and st["r"] < -1                  # gapped through 2.40 to 2.30, plus costs


def test_entry_never_uses_future_bars():
    rng = np.random.default_rng(5)
    cfg = SCConfig()
    for seed in range(30):
        p = 2.3 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, REG)))
        m1 = bars(list(p), pm_price=2.3)
        for mode in ("pullback", "immediate"):
            s = find_entry(m1, PM, PM, 2.0, 500_000, mode, cfg)
            if s:
                cut = find_entry(m1.iloc[:s.entry_idx], PM, PM, 2.0, 500_000, mode, cfg)
                # deciding on bar entry_idx-1 needs nothing after it (the fill bar itself is the next one)
                assert cut is None or cut.entry_idx == s.entry_idx


def test_report_shows_current_settings_and_out_of_sample_check():
    rng = np.random.default_rng(2)
    days = pd.date_range("2026-01-01", periods=60).date
    rows = []
    for d in days:
        for v in VARIANTS[:8]:
            for flt in ("keyword-strong", "any non-trap"):
                r = rng.normal(-0.1, 1.0)
                rows.append({"filter": flt, "variant": v, "day": d, "symbol": "X", "net_pct": r * 4, "r": r, "exit": "x"})
    rows += [{"filter": "keyword-strong", "variant": CURRENT, "day": d, "symbol": "Y", "net_pct": -1.0, "r": -0.3,
              "exit": "stop"} for d in days]
    text = "\n".join(report(pd.DataFrame(rows), 60, {"keyword-strong": 120, "any non-trap": 300}))
    assert "THE BOT AS SET UP NOW" in text and "second half" in text and "judged on the second" in text
