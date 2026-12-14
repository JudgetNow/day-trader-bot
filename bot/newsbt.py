"""Backtest the small-cap bot's NEWS strategy over months of real headlines and real minute prices.

Run on the Pi (in the background, ~20-60 min):   botnewstest           (last 120 days)
                                                  DAYS=200 botnewstest
Read the result when it's done:                   botnewsresult

What it replays, with the bot's own rules and code where possible:
  * every headline Alpaca has on a small cap ($1-$20, normally 100k+ shares a day), sorted by the bot's own
    headline rules (bot.smallcap.catalysts.triage): trap / strong / neutral. A trap that day rules the stock out.
  * the same checks as live: up 8%+ on the day, volume on pace, then the pullback entry (the bot's own
    pullback_step: dip 3-15% off the high, bounce 1.5%, above VWAP), stop under the dip low (at least 4% and
    4 cents, at most 10%), target 2x the risk, trailing stop (arms at +6%, trails 4%), out after 30 minutes.
  * headlines before the open are checked from 9:32 to 9:50, like the bot's "parked" news.
Two headline filters are shown, because the live bot's AI can't be replayed over thousands of old headlines:
  keyword-strong  only headlines the bot's rules call strong (stricter than the AI)
  any non-trap    every headline that isn't a trap (looser than the AI)
The live bot sits somewhere between the two.

Then 64 variations (pullback vs buy-at-once, holding 30/60/120 min or to the close, target 1.5/2/3R or none,
trailing on/off) are chosen on the FIRST half of the days and judged on the SECOND half.
Costs: 0.5% a round trip, and a stop that the price gaps through fills at the worse price.
Not modelled: halts, the AI's judgement, share counts (no free history), partial fills. Regular hours only.
"""
import itertools
import os
import time
from dataclasses import dataclass
from datetime import datetime, time as dtime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
COST_PCT = 0.5
MIN_GAP = 0.08
CURRENT = ("pullback", 30, 2.0, True)          # how the bot is set up today: entry, hold min, target R, trailing


# ============================ the strategy, bar by bar (pure functions) ============================
@dataclass
class Setup:
    entry_idx: int      # bar the order fills on (its open)
    ref: float          # price when the bot decided to buy
    stop: float


def _t(h, m):
    return dtime(h, m)


def find_entry(m1: pd.DataFrame, eval_from: int, eval_until: int, prev_close: float, avg_vol: float,
               mode: str, cfg) -> Setup | None:
    """From bar eval_from, apply the bot's checks; for parked news, retry each minute until eval_until.
    mode 'pullback' = the bot's dip-and-bounce entry; 'immediate' = buy as soon as the checks pass."""
    from .smallcap.engine import Watch, pullback_step
    tod = [t.time() for t in m1.index]
    o, h, l, c, v = (m1[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(m1)
    tp = (h + l + c) / 3
    cumv = np.cumsum(v)
    vwap = np.where(cumv > 0, np.cumsum(tp * v) / np.maximum(cumv, 1e-9), tp)
    reg = np.array([_t(9, 30) <= t < _t(16, 0) for t in tod])
    reg_cumv = np.cumsum(np.where(reg, v, 0.0))          # regular-session volume so far, at each bar
    start = None
    for i in range(eval_from, min(eval_until + 1, n)):
        if not reg[i] or tod[i] >= _t(15, 30):
            continue
        mins = (datetime.combine(m1.index[i].date(), tod[i]) - datetime.combine(m1.index[i].date(), _t(9, 30))
                ).total_seconds() / 60
        pace = avg_vol * max(0.05, mins / 390)
        if c[i] / prev_close - 1 >= MIN_GAP and reg_cumv[i] >= cfg.min_rel_volume * pace and 1 <= c[i] <= 20:
            start = i
            break
    if start is None or start + 1 >= n:
        return None
    day_high = h[:start + 1].max()

    def make(i, ref, low):
        # pullback: under the dip low (as the bot does); buy-at-once: the bot's flat stop_pct. Never inside the noise.
        base = low * (1 - cfg.stop_buffer_pct / 100) if low is not None else ref * (1 - cfg.stop_pct / 100)
        stop = min(base, ref * (1 - cfg.min_stop_pct / 100), ref - cfg.min_stop_cents / 100)
        if (ref - stop) / ref * 100 > cfg.max_stop_pct or i + 1 >= n or tod[i + 1] >= _t(15, 50):
            return None
        return Setup(i + 1, ref, stop)

    if mode == "immediate":
        return make(start, c[start], None)
    w = Watch("X", 0.0, max(c[start], day_high))
    if c[start] <= w.high * (1 - cfg.pullback_max_pct / 100):
        return None                                               # already faded
    if c[start] <= w.high * (1 - cfg.pullback_min_pct / 100):
        w.state, w.low = "pulling", c[start]
    for i in range(start + 1, min(n, start + 1 + cfg.watch_min)):
        if not reg[i]:
            break
        step = pullback_step(w, c[i], cfg)
        if step == "abandon":
            return None
        if step == "buy" and (not cfg.require_above_vwap or c[i] >= vwap[i]):
            return make(i, c[i], w.low)
    return None


def run_exit(m1: pd.DataFrame, s: Setup, hold_min: int, target_r: float | None, trailing: bool, cfg) -> dict | None:
    """Exit rules on minute bars. Stop checked before target in the same bar (the cautious assumption)."""
    o, h, l, c = (m1[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    tod = [t.time() for t in m1.index]
    e = s.entry_idx
    entry = o[e]
    if entry <= 0 or entry <= s.stop:
        return None
    risk = entry - s.stop
    stop, high = s.stop, entry
    target = entry + target_r * risk if target_r else None
    last = min(len(m1) - 1, e + hold_min)
    exit_px, why = None, "time"
    for j in range(e, last + 1):
        if tod[j] >= _t(15, 50):
            exit_px, why = o[j], "close"
            break
        if l[j] <= stop:
            exit_px = stop if j == e else min(stop, o[j])          # gapped through: the worse price
            why = "stop" if stop < entry else "trail"
            break
        if target is not None and h[j] >= target:
            exit_px, why = target, "target"
            break
        high = max(high, h[j])
        if trailing and high >= entry * (1 + cfg.trail_arm_pct / 100):
            stop = max(stop, high * (1 - cfg.trail_pct / 100))
    if exit_px is None:
        exit_px = c[last]
    pct = (exit_px / entry - 1) * 100 - COST_PCT
    return {"net_pct": pct, "r": (pct / 100 * entry) / risk, "exit": why}


# ============================ scoring ============================
def stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n": 0}
    r = df["r"].to_numpy(float)
    gl = -r[r <= 0].sum()
    wins, losses = r[r > 0], r[r <= 0]
    return {"n": len(r), "win": (r > 0).mean() * 100, "avg_r": r.mean(), "total_r": r.sum(),
            "pf": r[r > 0].sum() / gl if gl > 0 else float("inf"),
            "t": r.mean() / (r.std(ddof=1) / np.sqrt(len(r)) + 1e-12) if len(r) > 1 else 0.0,
            "avg_win_r": wins.mean() if len(wins) else 0.0, "avg_loss_r": losses.mean() if len(losses) else 0.0,
            "avg_pct": df["net_pct"].mean()}


def fmt(name, st) -> str:
    if not st.get("n"):
        return f"  {name:<44} no trades"
    pf = "inf" if st["pf"] == float("inf") else f"{st['pf']:.2f}"
    return (f"  {name:<44} {st['n']:4d} trades  win {st['win']:3.0f}%  avg {st['avg_r']:+.2f}R "
            f"({st['avg_pct']:+.2f}%)  total {st['total_r']:+6.1f}R  PF {pf}  t={st['t']:+.1f}  "
            f"avg win {st['avg_win_r']:+.2f}R / loss {st['avg_loss_r']:+.2f}R")


def variant_name(v) -> str:
    mode, hold, tr, trail = v
    return (f"{mode:<9} hold {'close' if hold >= 390 else f'{hold}m':>5} target {f'{tr}R' if tr else 'none':>4} "
            f"trail {'on' if trail else 'off'}")


VARIANTS = list(itertools.product(("pullback", "immediate"), (30, 60, 120, 390), (1.5, 2.0, 3.0, None), (True, False)))


def report(trades: pd.DataFrame, n_days: int, n_candidates: dict) -> list[str]:
    lines = [f"News-strategy backtest: {n_days} trading days. Results in R (1R = the amount risked on a trade; the bot",
             "risks about 1% of the account per trade, so +0.10R a trade is about +0.1% of the account per trade).", ""]
    for flt in ("keyword-strong", "any non-trap"):
        lines.append(f"Headline filter: {flt}  ({n_candidates.get(flt, 0)} stock-days had such news and got 8%+ that day)")
        sub = trades[trades["filter"] == flt]
        cur = sub[sub["variant"] == CURRENT]
        lines.append(fmt("THE BOT AS SET UP NOW: " + variant_name(CURRENT), stats(cur)))
        if len(cur):
            days = sorted(sub["day"].unique())
            cut = days[len(days) // 2 - 1]
            lines.append(fmt("    ...first half of the days", stats(cur[cur["day"] <= cut])))
            lines.append(fmt("    ...second half", stats(cur[cur["day"] > cut])))
        if len(sub):
            days = sorted(sub["day"].unique())
            cut = days[len(days) // 2 - 1]
            train, test = sub[sub["day"] <= cut], sub[sub["day"] > cut]
            scored = []
            for v, g in train.groupby("variant"):
                st = stats(g)
                if st["n"] >= 20:
                    scored.append((st["t"], v))
            scored.sort(reverse=True)
            lines.append(f"  Best 5 of {len(scored)} variations chosen on the first half, judged on the second:")
            for _, v in scored[:5]:
                st_tr, st_te = stats(train[train["variant"] == v]), stats(test[test["variant"] == v])
                ok = st_te.get("n", 0) >= 20 and st_te["avg_r"] > 0.05 and st_te["t"] > 2
                lines.append(f"    {variant_name(v):<44} first half {st_tr['avg_r']:+.2f}R ({st_tr['n']}) -> "
                             f"second half {st_te.get('avg_r', float('nan')):+.2f}R ({st_te.get('n', 0)}, "
                             f"t={st_te.get('t', 0):+.1f}){'  <<< HELD UP' if ok else ''}")
        lines.append("")
    lines += ["How to read it: the first line of each block answers 'does the bot's strategy make money?'. A",
              "variation only counts if it is positive in the second half (t above 2), which it was never chosen on."]
    return lines


# ============================ data ============================
def run(days: int, out_dir: str) -> list[str]:
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.requests import NewsRequest, StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import AssetClass, AssetStatus
    from alpaca.trading.requests import GetAssetsRequest
    from .config import Config
    from .funds import looks_like_fund
    from .smallcap.catalysts import is_common_stock_symbol, triage
    from .smallcap.config import SCConfig
    from .study import _daily_frame, _split_bars

    cfg, sc = Config(), SCConfig()
    log = lambda s: print(s, flush=True)
    data = StockHistoricalDataClient(cfg.alpaca_key, cfg.alpaca_secret)
    news = NewsClient(cfg.alpaca_key, cfg.alpaca_secret)
    trading = TradingClient(cfg.alpaca_key, cfg.alpaca_secret, paper=cfg.paper)
    end = datetime.now(timezone.utc) - timedelta(minutes=20)
    start = end - timedelta(days=days + 45)
    cutoff = (end - timedelta(days=days)).astimezone(NY).date()

    assets = trading.get_all_assets(GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY))
    major = {"NASDAQ", "NYSE", "AMEX", "ARCA", "BATS"}
    syms = [a.symbol for a in assets if a.tradable and is_common_stock_symbol(a.symbol)
            and str(getattr(a.exchange, "value", a.exchange)).upper() in major
            and not looks_like_fund(getattr(a, "name", ""))]
    log(f"Universe: {len(syms)} common stocks. Daily bars...")
    daily = {}
    for k in range(0, len(syms), 200):
        try:
            df = data.get_stock_bars(StockBarsRequest(symbol_or_symbols=syms[k:k + 200], timeframe=TimeFrame.Day,
                                                      start=start, end=end, feed=DataFeed.SIP)).df
            daily.update(_daily_frame(df))
        except Exception as e:
            log(f"  skipped a batch: {str(e)[:80]}")
        time.sleep(0.3)
    # stock-days the bot could ever have traded: small cap, liquid, and got 8%+ above yesterday's close
    eligible = {}
    for sym, d in daily.items():
        if len(d) < 25:
            continue
        pc = d["close"].shift()
        av = d["volume"].shift().rolling(20, min_periods=15).mean()
        for day, p, a, hi in zip(d.index, pc, av, d["high"]):
            if day >= cutoff and p and a and not np.isnan(p) and not np.isnan(a) and 1 <= p <= 20 and a >= 100_000 \
                    and hi / p - 1 >= MIN_GAP:
                eligible[(sym, day)] = (float(p), float(a))
    log(f"{len(eligible)} stock-days a small cap got 8%+ above yesterday's close. Reading the news...")

    # headlines, one day at a time (Alpaca pages through them)
    first_news: dict = {}           # (sym, day) -> {filter: (time, text)}
    traps: dict = {}                # (sym, day) -> earliest trap time
    wanted = {s for s, _ in eligible}
    day = cutoff
    n_articles = 0
    while day <= end.astimezone(NY).date():
        t0 = datetime.combine(day, _t(4, 0), NY)
        t1 = datetime.combine(day, _t(15, 30), NY)
        try:
            res = news.get_news(NewsRequest(start=t0, end=t1, sort="asc", limit=None))
            items = res.data.get("news", []) if hasattr(res, "data") else []
        except Exception as e:
            log(f"  news {day}: {str(e)[:80]}")
            items = []
        for n in items:
            n_articles += 1
            text = n.headline + (f". {n.summary}" if getattr(n, "summary", "") else "")
            at = n.created_at.astimezone(NY)
            verdict, _ = triage(text)
            for s in (n.symbols or []):
                key = (s.upper(), day)
                if s.upper() not in wanted or key not in eligible:
                    continue
                if verdict == "trap":
                    traps.setdefault(key, at)
                    continue
                slot = first_news.setdefault(key, {})
                slot.setdefault("any non-trap", (at, text))
                if verdict == "strong":
                    slot.setdefault("keyword-strong", (at, text))
        if day.weekday() == 4 or day.day == 1:
            log(f"  news read to {day} ({n_articles} articles so far)")
        day += timedelta(days=1)
    log(f"{len(first_news)} stock-days had usable news. Minute bars and the replay...")

    rows, n_candidates = [], {"keyword-strong": 0, "any non-trap": 0}
    by_day: dict = {}
    for (sym, d), slots in first_news.items():
        by_day.setdefault(d, []).append((sym, slots))
    for k, d in enumerate(sorted(by_day), 1):
        group = by_day[d]
        mins = {}
        for b in range(0, len(group), 60):
            try:
                df = data.get_stock_bars(StockBarsRequest(
                    symbol_or_symbols=[s for s, _ in group[b:b + 60]], timeframe=TimeFrame.Minute,
                    start=datetime.combine(d, _t(4, 0), NY), end=datetime.combine(d, _t(16, 0), NY),
                    feed=DataFeed.SIP)).df
                mins.update(_split_bars(df))
            except Exception as e:
                log(f"  {d}: minute bars failed ({str(e)[:60]})")
            time.sleep(0.3)
        for sym, slots in group:
            m1 = mins.get(sym)
            if m1 is None or len(m1) < 30:
                continue
            pc, av = eligible[(sym, d)]
            trap_at = traps.get((sym, d))
            times = m1.index
            for flt, (at, text) in slots.items():
                if trap_at is not None and trap_at <= at:
                    continue                                       # a trap came first: the bot steers clear
                n_candidates[flt] += 1
                if at.time() < _t(9, 30):                          # parked: checked 9:32-9:50
                    a = int(np.searchsorted(times, datetime.combine(d, _t(9, 32), NY)))
                    b = int(np.searchsorted(times, datetime.combine(d, _t(9, 50), NY)))
                else:
                    a = int(np.searchsorted(times, at + timedelta(seconds=30)))
                    b = a
                for mode in ("pullback", "immediate"):
                    setup = find_entry(m1, a, b, pc, av, mode, sc)
                    if setup is None:
                        continue
                    for v in VARIANTS:
                        if v[0] != mode:
                            continue
                        r = run_exit(m1, setup, v[1], v[2], v[3], sc)
                        if r:
                            rows.append({"filter": flt, "variant": v, "day": d, "symbol": sym, **r})
        if k % 10 == 0 or k == len(by_day):
            log(f"  {k}/{len(by_day)} days replayed")
    trades = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    if len(trades):
        trades.assign(variant=trades["variant"].map(variant_name)).to_csv(
            os.path.join(out_dir, "news_backtest_trades.csv"), index=False)
    n_days = len({d for (_, d) in eligible})
    return report(trades, n_days, n_candidates) if len(trades) else ["No trades at all: nothing to report."]


def main():
    days = int(os.getenv("DAYS", "120"))
    out_dir = os.getenv("STUDY_DIR", "journal")
    t = time.time()
    lines = run(days, out_dir)
    lines.append(f"(took {(time.time() - t) / 60:.0f} min)")
    text = "\n".join(lines)
    print(text, flush=True)
    with open(os.path.join(out_dir, "news_backtest_report.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
