"""Edge search: one strict, pre-registered test of every day-trading idea we can get data for.

Run on the Pi (background, first run ~1-1.5 hours because of downloads; later runs reuse the cache):
    botedge              start it
    botedgeresult        read the report (or the latest progress while it runs)

The rules of the search (fixed BEFORE any result was seen, so nothing can be tuned to the data):
  * Every idea is written down with its settings taken from the paper or textbook it comes from.
  * Each is scored on 2016-2021 ("dev"). Only ideas that clearly made money there after costs
    (t >= 2) go on to 2022-today ("holdout"), which is used exactly once.
  * On the holdout, the bar is raised for the number of ideas that got there (Holm correction), and
    both halves of the holdout must be positive. Survivors of that are the only things called an edge.
  * Costs per side: SPY/QQQ 0.5 bp, IWM/DIA 0.75 bp, other ETFs 1.5 bp, large-cap stocks 2 bp,
    crypto 20 bp (Alpaca's fees). Everything is also shown at double cost.
  * Ideas from a paper also show how they did AFTER the paper came out.

Data: Alpaca's whole-market (SIP) history (free once 15+ min old), Alpaca crypto bars. Stocks that have
since delisted are missing, so long-only stock ideas are judged against the average stock that day.
"""
