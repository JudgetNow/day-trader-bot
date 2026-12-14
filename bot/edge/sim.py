"""Trade accounting shared by every rule: fills, stops, targets, the position state machine, costs.

Conventions (the same for every rule, so no rule gets a kinder fill than another):
  * A decision made on a bar's close is filled at the NEXT bar's open.
  * A stop that a bar trades through fills at the stop, or at the bar's open if it gapped past it.
  * If a bar touches both the stop and the target, the stop is assumed to come first.
  * Breakout entries (stop orders) fill at the level, or at the bar's open if it gapped past it; the
    entry bar's whole range then counts against the stop (we can't see the order of ticks inside it).
  * Stop orders (breakout entries and stop-loss exits) pay STOP_SLIP extra: in a fast market the fill
    lands past the trigger. Profit targets (limit orders) only fill if price trades THROUGH the level by
    LIMIT_THROUGH, not on a touch (a touch may leave you unfilled at the back of the queue).
  * Everything is flat at the close. Costs are charged per side, scaled by position size.
"""
import numpy as np

STOP_SLIP = 0.5e-4        # 0.5 bp worse than the trigger on every stop-order fill
LIMIT_THROUGH = 1.0e-4    # a target must be exceeded by 1 bp to count as filled


class Book:
    """Trades as columns: day index, side (+1 long / -1 short), entry price, exit price, size (1 = 100%),
    and the bar the trade entered on (t, for checking that no decision used later bars)."""
    __slots__ = ("d", "side", "entry", "exit", "w", "t")

    def __init__(self):
        self.d, self.side, self.entry, self.exit, self.w, self.t = [], [], [], [], [], []

    def add(self, d: int, side: int, entry: float, exit_: float, w: float = 1.0, t: int = -1):
        if side == 0 or not (entry > 0 and exit_ > 0 and w > 0):
            return
        self.d.append(int(d))
        self.side.append(int(side))
        self.entry.append(float(entry))
        self.exit.append(float(exit_))
        self.w.append(float(w))
        self.t.append(int(t))

    def __len__(self):
        return len(self.d)

    def returns(self, cost: float, flip: bool = False) -> np.ndarray:
        """Net return of each trade as a fraction of capital: size * (side * move - 2 * cost)."""
        if not self.d:
            return np.zeros(0)
        side = np.asarray(self.side, float) * (-1.0 if flip else 1.0)
        move = np.asarray(self.exit, float) / np.asarray(self.entry, float) - 1.0
        return np.asarray(self.w, float) * (side * move - 2.0 * cost)

    def daily(self, n_days: int, cost: float, flip: bool = False):
        """(P&L per day, trades per day) over day indices 0..n_days-1."""
        pnl = np.zeros(n_days)
        cnt = np.zeros(n_days, int)
        if self.d:
            d = np.asarray(self.d)
            np.add.at(pnl, d, self.returns(cost, flip))
            np.add.at(cnt, d, 1)
        return pnl, cnt

    def subset(self, keep_days) -> "Book":
        keep = set(int(x) for x in keep_days)
        b = Book()
        for i, d in enumerate(self.d):
            if d in keep:
                b.add(d, self.side[i], self.entry[i], self.exit[i], self.w[i], self.t[i])
        return b

    def scaled(self, w_by_day: np.ndarray) -> "Book":
        b = Book()
        for i, d in enumerate(self.d):
            w = w_by_day[d]
            if np.isfinite(w) and w > 0:
                b.add(d, self.side[i], self.entry[i], self.exit[i], self.w[i] * w, self.t[i])
        return b


def walk(o, h, l, c, side: int, k: int, stop: float = np.nan, target: float = np.nan,
         end: int | None = None, entry_at_open: bool = True) -> float:
    """Exit price for a position entered during bar k (at its open if entry_at_open, else mid-bar by a
    stop order), held to the close of bar `end` (default: the last bar), leaving early at stop/target."""
    last = len(c) - 1 if end is None else end
    has_stop, has_tgt = stop == stop, target == target          # NaN-safe "is set"
    for j in range(k, last + 1):
        mid_bar_entry = (j == k and not entry_at_open)
        if side > 0:
            if has_stop and l[j] <= stop:
                return (stop if mid_bar_entry else min(o[j], stop)) * (1 - STOP_SLIP)
            if has_tgt and h[j] >= target * (1 + LIMIT_THROUGH):
                return target if mid_bar_entry else max(o[j], target)
        else:
            if has_stop and h[j] >= stop:
                return (stop if mid_bar_entry else max(o[j], stop)) * (1 + STOP_SLIP)
            if has_tgt and l[j] <= target * (1 - LIMIT_THROUGH):
                return target if mid_bar_entry else min(o[j], target)
    return c[last]


def stop_entry(o_j: float, level: float, side: int) -> float:
    """Fill of a breakout (stop) order on a bar that traded through `level`."""
    return (max(o_j, level) * (1 + STOP_SLIP)) if side > 0 else (min(o_j, level) * (1 - STOP_SLIP))


def run_machine(g, days, enter_long, enter_short, exit_long, exit_short, *, first: int, last_entry: int,
                reverse: bool = False) -> Book:
    """Position state machine on a Grid. Signal arrays are (D, S) bools read at each bar's CLOSE; the
    trade happens at the next bar's open. New entries only for signals on bars first..last_entry; exits
    any time; flat at the day's close. reverse=True flips long<->short in one go on an opposite entry."""
    b = Book()
    S = g.S
    for d in days:
        pos, entry, t_in = 0, 0.0, -1
        o, c = g.o[d], g.c[d]
        el, es, xl, xs = enter_long[d], enter_short[d], exit_long[d], exit_short[d]
        for s in range(first, S - 1):
            px = o[s + 1]
            if pos == 1 and (xl[s] or (reverse and es[s])):
                b.add(d, 1, entry, px, t=t_in)
                pos = 0
                if reverse and es[s] and s <= last_entry:
                    pos, entry, t_in = -1, px, s + 1
                continue
            if pos == -1 and (xs[s] or (reverse and el[s])):
                b.add(d, -1, entry, px, t=t_in)
                pos = 0
                if reverse and el[s] and s <= last_entry:
                    pos, entry, t_in = 1, px, s + 1
                continue
            if pos == 0 and s <= last_entry:
                if el[s]:
                    pos, entry, t_in = 1, px, s + 1
                elif es[s]:
                    pos, entry, t_in = -1, px, s + 1
        if pos:
            b.add(d, pos, entry, c[S - 1], t=t_in)
    return b


def run_target(g, days, want, *, first: int, last_entry: int) -> Book:
    """Stop-and-reverse on a wanted position: want[d, s] in {-1, 0, +1} after bar s's close."""
    w = np.nan_to_num(want, nan=0.0)
    return run_machine(g, days, w > 0, w < 0, w <= 0, w >= 0, first=first, last_entry=last_entry, reverse=True)
