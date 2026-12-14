"""The whole botedge run (downloads -> three stages -> report) against a fake Alpaca, twice: the second run
must come entirely from the cache and give the same answer."""
import os
import sys
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from edge_synth import make_bars                                         # noqa: E402

import bot.edge.fetch as F                                               # noqa: E402
import bot.edge.run as R                                                 # noqa: E402

STOCKS = [f"S{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(45)]
END = date(2026, 11, 27)


class FakeAlpaca:
    def __init__(self):
        self.calls = 0
        self.frames = {}

    def bars(self, sym, minutes):
        key = (sym, minutes)
        if key not in self.frames:
            seed = sum(map(ord, sym)) + (0 if minutes == "day" else minutes)
            if minutes == "day":
                m = make_bars(seed=seed, start=date(2015, 11, 2), end=END, minutes=30, steps_per_min=1,
                              daily_vol=0.02)
                ny = m.index.tz_convert("America/New_York")
                daily = m.groupby(ny.date).agg({"close": "last", "volume": "sum"})
                idx = pd.DatetimeIndex([datetime(d.year, d.month, d.day, 5, tzinfo=timezone.utc) for d in daily.index])
                vol = daily["volume"].to_numpy() * (1 + (sum(map(ord, sym)) % 7))          # different sizes
                self.frames[key] = pd.DataFrame({"open": daily["close"].to_numpy(), "high": daily["close"].to_numpy(),
                                                 "low": daily["close"].to_numpy(), "close": daily["close"].to_numpy(),
                                                 "volume": vol, "vwap": daily["close"].to_numpy()}, index=idx)
            else:
                self.frames[key] = make_bars(seed=seed, start=date(2015, 12, 1), end=END, minutes=minutes,
                                             steps_per_min=1, p0=50 + seed % 100)
        return self.frames[key]

    def stock(self, symbols, timeframe, start, end, adjustment):
        self.calls += 1
        syms = [symbols] if isinstance(symbols, str) else list(symbols)
        unit = str(getattr(timeframe.unit, "value", timeframe.unit))
        minutes = "day" if unit.lower().startswith("day") else int(timeframe.amount)
        parts = []
        for s in syms:
            df = self.bars(s, minutes)
            df = df[(df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end))]
            if len(df):
                parts.append(df.assign(symbol=s).set_index("symbol", append=True).swaplevel(0, 1))
        if not parts:
            return pd.DataFrame()
        out = pd.concat(parts)
        out.index.names = ["symbol", "timestamp"]
        return out


@pytest.fixture()
def fake(monkeypatch, tmp_path):
    api = FakeAlpaca()
    monkeypatch.setattr(F.time, "sleep", lambda s: None)            # no pacing / back-off waits in tests
    monkeypatch.setattr(F.Fetcher, "_stock", lambda self, *a: api.stock(*a))
    monkeypatch.setattr(F.Fetcher, "check_sip", lambda self: None)
    monkeypatch.setattr(F.Fetcher, "stock_list", lambda self: STOCKS)

    def crypto(self, sym):
        idx = pd.date_range("2021-01-01", "2026-11-27", freq="h", tz="UTC")
        rng = np.random.default_rng(len(sym))
        p = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, len(idx))))
        return pd.DataFrame({"open": np.r_[100, p[:-1]], "high": p, "low": p, "close": p, "volume": 1.0,
                             "vwap": p}, index=idx)

    monkeypatch.setattr(F.Fetcher, "crypto_bars", crypto)
    monkeypatch.setattr(F, "CORE", ["SPY", "QQQ", "IWM", "DIA"])
    monkeypatch.setattr(F, "SECTORS", ["XLK", "XLF"])
    monkeypatch.setenv("EDGE_DIR", str(tmp_path))
    monkeypatch.setenv("EDGE_XS_TOP", "32")
    monkeypatch.setenv("ALPACA_API_KEY", "x")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    return api, tmp_path


def test_full_run_twice_second_from_cache(fake):
    api, out = fake
    R.main()
    report = (out / "edge_report.txt").read_text()
    assert "VERDICT" in report and "STILL RUNNING" not in report
    for rid in ("A1", "A6", "B3", "C1", "D1", "E2", "F1", "F6", "G1"):
        assert f"  {rid} " in report, rid
    f1 = next(ln for ln in report.splitlines() if ln.startswith("  F1 "))
    assert "    0/yr" not in f1                                       # large-cap ideas actually traded
    assert "Large caps: top 32" in report and "Crypto BTC/USD, ETH/USD" in report
    first_calls = api.calls
    R.main()
    assert api.calls == first_calls                                 # nothing downloaded again
    again = (out / "edge_report.txt").read_text()
    strip = lambda t: [ln for ln in t.splitlines() if not ln.startswith("EDGE SEARCH")]
    assert strip(again) == strip(report)
    assert (out / "edge_results.json").exists()
