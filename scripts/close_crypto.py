"""One-off cleanup: cancel open crypto orders and close crypto positions on the bot's PAPER account.

Stock orders and positions are left alone. Refuses to run against a live account.
Usage (GitHub Actions, keys from secrets): python scripts/close_crypto.py
"""
import sys

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetClass, QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

from bot.config import Config

cfg = Config()
cfg.validate()
if not cfg.paper:
    sys.exit("close_crypto only runs on a paper account (ALPACA_PAPER=true).")
t = TradingClient(cfg.alpaca_key, cfg.alpaca_secret, paper=True)

orders = [o for o in t.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500))
          if o.asset_class == AssetClass.CRYPTO]
for o in orders:
    t.cancel_order_by_id(o.id)
    print(f"cancelled crypto order {o.symbol} {o.side} {o.qty}")
positions = [p for p in t.get_all_positions() if p.asset_class == AssetClass.CRYPTO]
for p in positions:
    t.close_position(p.symbol)
    print(f"closed crypto position {p.symbol} qty {p.qty}")
print(f"done: {len(orders)} crypto order(s) cancelled, {len(positions)} crypto position(s) closed")
