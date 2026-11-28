"""Record books, public trades, our fills and social-media posts.

Uses optibook.exporter.Exporter on the hackathon VS Code (writes to ./exports/, timestamp prepended),
or an identical local CSV writer otherwise. Because only ONE connection per team is allowed,
the market maker records through this class too; run this module standalone only when no bot is running.

    python -m src.optibook_bot.recorder --seconds 600
"""
from __future__ import annotations
import argparse
import csv
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config

try:
    from optibook.exporter import Exporter as _Exporter
except ImportError:  # pragma: no cover
    _Exporter = None


class LocalExporter:
    """Same interface/format as optibook.exporter.Exporter."""

    def __init__(self, folder: str = "exports"):
        self.folder = Path(folder); self.folder.mkdir(exist_ok=True)

    def export(self, data):
        ts = datetime.now(timezone.utc).isoformat()
        for name, rows in data.items():
            with open(self.folder / name, "a", newline="") as f:
                w = csv.writer(f)
                for r in rows:
                    w.writerow([ts, *r])


HEADERS = {
    "books.csv": ["instrument", "bid", "bid_vol", "ask", "ask_vol", "bid2", "ask2"],
    "ticks.csv": ["instrument", "price", "volume", "aggressor", "buyer", "seller"],
    "fills.csv": ["instrument", "side", "price", "volume", "order_id"],
    "feeds.csv": ["post", "tickers"],
    "pnl.csv": ["pnl", *config.STOCKS],
}


def tickers_in(text: str) -> list[str]:
    t = f" {text.lower()} "
    return [s for s, words in config.ALIASES.items() if any(w in t for w in words)]


class Recorder:
    def __init__(self, ex, exporter=None, folder: str = "exports"):
        self.ex = ex
        self.out = exporter or (_Exporter() if _Exporter else LocalExporter(folder))
        self.last_book: dict[str, tuple] = {}
        if not (Path(folder) / "books.csv").exists():
            self.out.export({k: [v] for k, v in HEADERS.items()})  # header rows (with a timestamp col)

    def snapshot(self, raw) -> dict:
        """raw = underlying optibook client (SafeExchange.e). Returns new feed posts and public trade ticks for strategies."""
        rows = {k: [] for k in HEADERS}
        ticks: dict[str, list] = {}
        own_ids: set = set()
        for s in config.STOCKS:
            b = raw.get_last_price_book(s)
            if b is not None and b.bids and b.asks:
                key = (b.bids[0].price, b.bids[0].volume, b.asks[0].price, b.asks[0].volume)
                if key != self.last_book.get(s):  # only log changes -> smaller files
                    self.last_book[s] = key
                    rows["books.csv"].append([s, *key,
                                              b.bids[1].price if len(b.bids) > 1 else "",
                                              b.asks[1].price if len(b.asks) > 1 else ""])
            ticks[s] = raw.poll_new_trade_ticks(s)
            for t in ticks[s]:
                rows["ticks.csv"].append([s, t.price, t.volume, t.aggressor_side, t.buyer, t.seller])
            for t in raw.poll_new_trades(s):
                own_ids.add(getattr(t, "trade_id", None))
                rows["fills.csv"].append([s, t.side, t.price, t.volume, t.order_id])
        posts = raw.poll_new_social_media_feeds()
        for p in posts:
            rows["feeds.csv"].append([str(p.post).replace("\n", " "), "|".join(tickers_in(str(p.post)))])
        rows = {k: v for k, v in rows.items() if v}
        if rows:
            self.out.export(rows)
        own_ids.discard(None)
        return {"posts": posts, "ticks": ticks, "own_trade_ids": own_ids}

    def log_pnl(self, raw):
        try:
            pnl = raw.get_pnl()
        except Exception:
            pnl = ""
        pos = raw.get_positions()
        self.out.export({"pnl.csv": [[pnl, *[pos.get(s, 0) for s in config.STOCKS]]]})


def main():
    from .client import connect
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--interval", type=float, default=0.2)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    ex = connect(mock=a.mock)
    rec = Recorder(ex.e)
    end = time.time() + a.seconds
    i = 0
    while time.time() < end:
        if hasattr(ex.e, "step"):
            ex.e.step()
        rec.snapshot(ex.e)
        if i % 25 == 0:
            rec.log_pnl(ex.e)
        i += 1
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
