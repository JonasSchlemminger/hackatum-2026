"""Offline stand-in that mimics the optibook synchronous client's method names and return types.

Prices: correlated random walks (a common "AI factor" + idiosyncratic noise), so the exploration
script has something to find. Fills: our resting orders fill when the simulated mid crosses them.
"""
from __future__ import annotations
import itertools
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import SimpleNamespace as NS

from . import config


@dataclass
class _Resp:
    success: bool
    order_id: int | None = None
    error_reason: str | None = None


def _pv(price, volume):
    return NS(price=round(price, 2), volume=volume)


@dataclass
class MockExchange:
    seed: int = 0
    start_prices: dict = field(default_factory=lambda: {
        "AMD": 160, "AVGO": 330, "CRWV": 110, "MU": 140, "NBIS": 90, "NVDA": 180, "SNDK": 70, "VRT": 150})
    half_spread_ticks: float = 2
    # follower -> (leader, lag_steps, beta): follower copies beta x the leader's return from lag steps ago
    links: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.mid = dict(self.start_prices)
        self.pos = {s: 0 for s in config.STOCKS}
        self.cash = 0.0
        self.orders: dict[str, dict[int, NS]] = {s: {} for s in config.STOCKS}
        self.ids = itertools.count(1)
        self.ticks = {s: [] for s in config.STOCKS}
        self.new_trades = {s: [] for s in config.STOCKS}
        self.feeds: list = []
        self.connected = False
        self.t = 0                                    # simulated steps (use as a clock in tests)
        self.rets = {s: [] for s in config.STOCKS}    # per-step log-return history

    # --- connection ---
    def connect(self): self.connected = True
    def disconnect(self): self.connected = False
    def is_connected(self): return self.connected

    # --- simulation ---
    def step(self, n: int = 1):
        for _ in range(n):
            self.t += 1
            factor = self.rng.gauss(0, 0.002)
            for s in sorted(config.STOCKS, key=lambda x: x in self.links):   # leaders before followers
                if s in self.links:
                    leader, lag, b = self.links[s]
                    hist = self.rets[leader]
                    lead_ret = hist[-1 - lag] if len(hist) > lag else 0.0
                    r = b * lead_ret + self.rng.gauss(0, 0.0003)
                else:
                    beta = 1.5 if s in ("NVDA", "CRWV", "NBIS") else 1.0
                    r = beta * factor + self.rng.gauss(0, 0.001)
                self.mid[s] *= 1 + r
                self.rets[s].append(r)
                del self.rets[s][:-50]
                self._match(s)
            if self.rng.random() < 0.01:
                s = self.rng.choice(config.STOCKS)
                good = self.rng.random() < 0.5
                self.feeds.append(NS(timestamp=datetime.now(timezone.utc),
                                     post=f"{s} {'beats estimates, guidance raised' if good else 'misses, guidance cut'}",
                                     meta_data=None))
                self.mid[s] *= 1.01 if good else 0.99

    def _match(self, s):
        m = self.mid[s]
        for oid, o in list(self.orders[s].items()):
            if (o.side == "bid" and m <= o.price) or (o.side == "ask" and m >= o.price):
                self._fill(s, o.side, o.price, o.volume, oid)
                del self.orders[s][oid]

    def _fill(self, s, side, price, vol, oid):
        sign = 1 if side == "bid" else -1
        self.pos[s] += sign * vol
        self.cash -= sign * vol * price
        now = datetime.now(timezone.utc)
        self.new_trades[s].append(NS(timestamp=now, order_id=oid, trade_id=oid, instrument_id=s,
                                     price=price, volume=vol, side=side))
        self.ticks[s].append(NS(timestamp=now, instrument_id=s, price=price, volume=vol,
                                aggressor_side="ask" if side == "bid" else "bid",
                                buyer="us" if side == "bid" else "bot", seller="bot" if side == "bid" else "us",
                                trade_id=oid))

    # --- optibook API surface ---
    def get_instruments(self):
        return {s: NS(instrument_id=s, tick_size=config.TICK) for s in config.STOCKS}
    get_tradable_instruments = get_instruments

    def get_last_price_book(self, s):
        m, h = self.mid[s], self.half_spread_ticks * config.TICK
        bid = round(int(m / config.TICK) * config.TICK - h + config.TICK, 2)
        return NS(timestamp=datetime.now(timezone.utc), instrument_id=s,
                  bids=[_pv(bid - i * config.TICK, 20 + 10 * i) for i in range(3)],
                  asks=[_pv(bid + 2 * h + i * config.TICK, 20 + 10 * i) for i in range(3)])

    def get_positions(self): return dict(self.pos)
    def get_cash(self): return self.cash
    def get_pnl(self, valuations=None):
        v = valuations or self.mid
        return self.cash + sum(self.pos[s] * v[s] for s in self.pos)

    def get_outstanding_orders(self, s): return dict(self.orders[s])

    def insert_order(self, s, *, price, volume, side, order_type="limit"):
        if not self.connected:
            raise AssertionError("Cannot call function until connected. Call connect() first")
        for o in self.orders[s].values():   # like the real exchange: self-trades raise
            if (side == "bid" and o.side == "ask" and o.price <= price) or (side == "ask" and o.side == "bid" and o.price >= price):
                raise RuntimeError("remote exception: Order canceled because it would lead to a self-trade")
        oid = next(self.ids)
        book = self.get_last_price_book(s)
        crosses = (side == "bid" and price >= book.asks[0].price) or (side == "ask" and price <= book.bids[0].price)
        if crosses:
            px = book.asks[0].price if side == "bid" else book.bids[0].price
            self._fill(s, side, px, volume, oid)
        elif order_type == "limit":
            self.orders[s][oid] = NS(order_id=oid, instrument_id=s, price=price, volume=volume, side=side)
        return _Resp(True, oid)

    def amend_order(self, s, *, order_id, volume):
        if order_id not in self.orders[s]:
            return _Resp(False, error_reason="unknown order")
        self.orders[s][order_id].volume = volume
        return _Resp(True)

    def delete_order(self, s, *, order_id):
        return _Resp(self.orders[s].pop(order_id, None) is not None)

    def delete_orders(self, s): self.orders[s].clear()

    def poll_new_trades(self, s):
        out, self.new_trades[s] = self.new_trades[s], []
        return out

    def poll_new_trade_ticks(self, s):
        out, self.ticks[s] = self.ticks[s], []
        return out

    def poll_new_social_media_feeds(self):
        out, self.feeds = self.feeds, []
        return out
