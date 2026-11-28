"""Starter market maker for all 8 stocks.

    python -m src.optibook_bot.market_maker              # live on the hackathon VS Code
    python -m src.optibook_bot.market_maker --mock --seconds 30

Design choices that matter more than parameters:
* Only requote a side when its target price moved >= 1 tick (saves rate budget: 8 stocks x 2 sides).
* Never cross our own fair value; never quote through the opposite best price.
* Inventory skew pulls quotes toward flattening; the SafeExchange checks make limit breaches impossible.
* Records everything through Recorder (one connection per team, so the bot is also the data logger).
"""
from __future__ import annotations
import argparse
import logging
import signal
import time
from dataclasses import dataclass

from . import config
from .client import SafeExchange, connect
from .news import signals
from .recorder import Recorder

log = logging.getLogger("mm")


@dataclass
class Params:
    half_spread_ticks: float = 2      # distance from fair value
    size: int = 10
    skew_ticks_per_100: float = 4     # at +100 position, shift quotes down 4 ticks
    news_ticks: float = 0             # fair value shift per unit sentiment (0 = off until you've measured it)
    news_decay_s: float = 30
    loop_sleep: float = 0.1
    max_abs_pos_to_quote_both: int = 80


def microprice(book):
    if book is None or not book.bids or not book.asks:
        return None
    b, a = book.bids[0], book.asks[0]
    if b.volume + a.volume == 0:
        return (b.price + a.price) / 2
    return (b.price * a.volume + a.price * b.volume) / (b.volume + a.volume)


def round_tick(x):
    return round(round(x / config.TICK) * config.TICK, 2)


class MarketMaker:
    def __init__(self, ex: SafeExchange, p: Params, stocks=config.STOCKS, record: bool = True):
        self.ex, self.p, self.stocks = ex, p, list(stocks)
        self.resting: dict[tuple[str, str], tuple[int, float]] = {}  # (stock, side) -> (order_id, price)
        self.news: dict[str, tuple[float, float]] = {}               # stock -> (sentiment, time)
        self.rec = Recorder(ex.e) if record else None

    def fair(self, s, book):
        f = microprice(book)
        if f is None:
            return None
        if s in self.news and self.p.news_ticks:
            sent, t0 = self.news[s]
            w = max(0.0, 1 - (time.time() - t0) / self.p.news_decay_s)
            f += sent * w * self.p.news_ticks * config.TICK
        return f

    def targets(self, s, book, pos):
        f = self.fair(s, book)
        if f is None:
            return {}
        center = f - self.p.skew_ticks_per_100 * config.TICK * pos / 100
        hs = self.p.half_spread_ticks * config.TICK
        bid = min(round_tick(center - hs), round_tick(book.asks[0].price - config.TICK))
        ask = max(round_tick(center + hs), round_tick(book.bids[0].price + config.TICK))
        out = {}
        if pos < self.p.max_abs_pos_to_quote_both or pos < 0:
            out["bid"] = bid
        if pos > -self.p.max_abs_pos_to_quote_both or pos > 0:
            out["ask"] = ask
        return out

    def sync_side(self, s, side, target, live_ids):
        cur = self.resting.get((s, side))
        if cur and cur[0] not in live_ids:       # filled or cancelled
            self.resting.pop((s, side)); cur = None
        if target is None:
            if cur:
                self.ex.delete(s, cur[0]); self.resting.pop((s, side))
            return
        if cur and abs(cur[1] - target) < config.TICK / 2:
            return                                # already where we want it: costs nothing
        if cur:
            self.ex.delete(s, cur[0]); self.resting.pop((s, side))
        oid = self.ex.insert(s, side, target, self.p.size)
        if oid is not None:
            self.resting[(s, side)] = (oid, target)

    def step(self):
        if self.rec:
            for post in self.rec.snapshot(self.ex.e)["posts"]:
                for s, sent in signals(str(post.post)).items():
                    self.news[s] = (sent, time.time())
                    log.info("news %s %+.1f: %s", s, sent, str(post.post)[:80])
        positions = self.ex.positions()
        for s in self.stocks:
            book = self.ex.book(s)
            if book is None or not book.bids or not book.asks:
                continue
            tg = self.targets(s, book, positions.get(s, 0))
            live = set(self.ex.outstanding(s).keys())
            for side in ("bid", "ask"):
                self.sync_side(s, side, tg.get(side), live)

    def shutdown(self):
        self.ex.shutdown(self.stocks)


def _on_sigterm(*_):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)   # a 2nd pkill must not interrupt the cleanup
    raise KeyboardInterrupt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--seconds", type=float, default=float("inf"))
    ap.add_argument("--stocks", nargs="*", default=config.STOCKS)
    ap.add_argument("--size", type=int, default=Params.size)
    ap.add_argument("--half-spread", type=float, default=Params.half_spread_ticks)
    ap.add_argument("--news-ticks", type=float, default=Params.news_ticks)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    ex = connect(mock=a.mock)
    mm = MarketMaker(ex, Params(size=a.size, half_spread_ticks=a.half_spread, news_ticks=a.news_ticks), a.stocks)
    end, last_log = time.time() + a.seconds, 0.0
    signal.signal(signal.SIGTERM, _on_sigterm)   # `pkill -f optibook_bot` cancels our orders like Ctrl-C
    try:
        while time.time() < end:
            if hasattr(ex.e, "step"):
                ex.e.step()            # advance the mock market
            if not ex.ensure_connected():
                time.sleep(2)
                continue
            try:
                mm.step()
            except Exception:
                log.exception("step failed")
                mm.shutdown(); mm.resting.clear()
                time.sleep(0.5)
            if time.time() - last_log > 5:
                last_log = time.time()
                if mm.rec:
                    mm.rec.log_pnl(ex.e)
                log.info("pnl=%s pos=%s blocked=%d", ex.pnl(), ex.positions(), ex.rejected)
            time.sleep(mm.p.loop_sleep)
    except KeyboardInterrupt:
        pass
    finally:
        mm.shutdown()
        log.info("final pnl=%s pos=%s", ex.pnl(), ex.positions())


if __name__ == "__main__":
    main()
