"""Calendar flags for trading days, all knowable before the day starts.

FOMC: scheduled policy-statement days (2:00 pm ET), checked against federalreserve.gov calendars.
Unscheduled moves (Mar 3 and Mar 15, 2020) are left out: the effect studied is about scheduled days.
"""
from datetime import date, timedelta

import numpy as np

from .grid import int_day

FOMC = {
    2016: ["01-27", "03-16", "04-27", "06-15", "07-27", "09-21", "11-02", "12-14"],
    2017: ["02-01", "03-15", "05-03", "06-14", "07-26", "09-20", "11-01", "12-13"],
    2018: ["01-31", "03-21", "05-02", "06-13", "08-01", "09-26", "11-08", "12-19"],
    2019: ["01-30", "03-20", "05-01", "06-19", "07-31", "09-18", "10-30", "12-11"],
    2020: ["01-29", "04-29", "06-10", "07-29", "09-16", "11-05", "12-16"],
    2021: ["01-27", "03-17", "04-28", "06-16", "07-28", "09-22", "11-03", "12-15"],
    2022: ["01-26", "03-16", "05-04", "06-15", "07-27", "09-21", "11-02", "12-14"],
    2023: ["02-01", "03-22", "05-03", "06-14", "07-26", "09-20", "11-01", "12-13"],
    2024: ["01-31", "03-20", "05-01", "06-12", "07-31", "09-18", "11-07", "12-18"],
    2025: ["01-29", "03-19", "05-07", "06-18", "07-30", "09-17", "10-29", "12-10"],
    2026: ["01-28", "03-18", "04-29", "06-17", "07-29", "09-16", "10-28", "12-09"],
}
FOMC_DAYS = {int(f"{y}{md.replace('-', '')}") for y, mds in FOMC.items() for md in mds}


def _dates(days):
    return [int_day(x) for x in days]


def fomc(days) -> np.ndarray:
    return np.array([int(x) in FOMC_DAYS for x in days])


def pre_holiday(days) -> np.ndarray:
    """Last trading day before a weekday the market was shut (needs the next trading day in the data;
    the final day in the data is never flagged)."""
    ds = _dates(days)
    out = np.zeros(len(ds), bool)
    for i in range(len(ds) - 1):
        gap = ds[i + 1] - ds[i]
        weekdays_between = sum(1 for k in range(1, gap.days) if (ds[i] + timedelta(k)).weekday() < 5)
        out[i] = 0 < weekdays_between <= 2          # longer gaps are holes in the data, not holidays
    return out


def turn_of_month(days, before: int = 1, after: int = 3) -> np.ndarray:
    """Last `before` trading days of each month and the first `after` of the next."""
    ds = _dates(days)
    n = len(ds)
    out = np.zeros(n, bool)
    months = [(d.year, d.month) for d in ds]
    for i in range(n):
        k = i
        while k > 0 and months[k - 1] == months[i]:
            k -= 1
        pos_in_month = i - k                      # 0 = first trading day of the month
        if pos_in_month < after and k > 0:        # (k > 0: we can see the month began here)
            out[i] = True
        j = i
        while j + 1 < n and months[j + 1] == months[i]:
            j += 1
        if j + 1 < n and j - i < before:          # j+1 < n: the month's end is in the data
            out[i] = True
    return out


def third_friday(y: int, m: int) -> date:
    d = date(y, m, 15)
    while d.weekday() != 4:
        d += timedelta(1)
    return d


def opex(days) -> np.ndarray:
    """Monthly options expiry: the third Friday, or the trading day before it when it's a holiday."""
    ds = _dates(days)
    s = set(ds)
    targets = set()
    for y, m in {(d.year, d.month) for d in ds}:
        t = third_friday(y, m)
        while t not in s and t >= date(y, m, 1):
            t -= timedelta(1)
        targets.add(t)
    return np.array([d in targets for d in ds])


def opex_week(days) -> np.ndarray:
    ds = _dates(days)
    weeks = {third_friday(d.year, d.month).isocalendar()[:2] for d in ds}
    return np.array([d.isocalendar()[:2] in weeks for d in ds])


def weekday(days, wd: int) -> np.ndarray:
    return np.array([d.weekday() == wd for d in _dates(days)])
