"""Safe wrapper around optibook.synchronous_client.Exchange.

Every insert/amend/delete goes through a token-bucket rate limiter and pre-trade limit checks,
so a bug in a strategy cannot get the team disconnected (rate) or rejected (limits).

On the hackathon VS Code: `connect()` returns the real exchange (credentials are pre-configured).
Locally (no optibook package): falls back to MockExchange so everything still runs.
"""
from __future__ import annotations
import logging
import threading
import time
from collections import deque

from . import config

log = logging.getLogger(__name__)

try:  # only available on Optiver's hosted VS Code
    from optibook.synchronous_client import Exchange as _OptibookExchange
    HAVE_OPTIBOOK = True
except ImportError:  # pragma: no cover - depends on environment
    _OptibookExchange = None
    HAVE_OPTIBOOK = False


class RateLimiter:
    """Sliding-window limiter: at most `rate` requests in any 1-second window. Blocks (sleeps) when full."""

    def __init__(self, rate: int = config.SAFE_RATE, clock=time.monotonic, sleep=time.sleep, min_gap: float | None = None):
        self.rate, self.clock, self.sleep = rate, clock, sleep
        # also space requests out: a burst of `rate` requests in a few ms can look like > 25/s to the server
        self.min_gap = (0.5 / rate) if min_gap is None else min_gap
        self.sent: deque[float] = deque()
        self.lock = threading.Lock()

    def acquire(self, n: int = 1) -> None:
        for _ in range(n):
            with self.lock:
                if self.sent and self.clock() - self.sent[-1] < self.min_gap:   # spacing (single sleep, no loop)
                    self.sleep(self.min_gap - (self.clock() - self.sent[-1]))
                while True:
                    now = self.clock()
                    while self.sent and now - self.sent[0] >= 1.0:
                        self.sent.popleft()
                    if len(self.sent) < self.rate:
                        self.sent.append(now)
                        break
                    self.sleep(1.0 - (now - self.sent[0]) + 1e-3)

    def available(self) -> int:
        now = self.clock()
        return self.rate - sum(1 for t in self.sent if now - t < 1.0)


class SafeExchange:
    def __init__(self, exchange, rate: int = config.SAFE_RATE,
                 position_limit: int = config.POSITION_LIMIT,
                 outstanding_limit: int = config.OUTSTANDING_LIMIT, limiter: RateLimiter | None = None):
        self.e = exchange
        self.limiter = limiter or RateLimiter(rate)
        self.position_limit = position_limit
        self.outstanding_limit = outstanding_limit
        self.rejected = 0
        self.errors = 0

    # ---------- read-only (no rate cost) ----------
    def book(self, instrument: str):
        return self.e.get_last_price_book(instrument)

    def best(self, instrument: str):
        """(best_bid, best_ask) prices or None."""
        b = self.book(instrument)
        if b is None:
            return None, None
        return (b.bids[0].price if b.bids else None), (b.asks[0].price if b.asks else None)

    def positions(self) -> dict[str, int]:
        return self.e.get_positions()

    def outstanding(self, instrument: str):
        return self.e.get_outstanding_orders(instrument)

    def pnl(self) -> float | None:
        try:
            return self.e.get_pnl()
        except Exception:  # no trade ticks yet
            return None

    # ---------- limit checks ----------
    def can_insert(self, instrument: str, side: str, volume: int) -> tuple[bool, str]:
        """Worst case: all our resting orders on that side fill, plus this one."""
        if volume <= 0:
            return False, "volume<=0"
        pos = self.positions().get(instrument, 0)
        orders = self.outstanding(instrument).values()
        resting_bid = sum(o.volume for o in orders if o.side == "bid")
        resting_ask = sum(o.volume for o in orders if o.side == "ask")
        if resting_bid + resting_ask + volume > self.outstanding_limit:
            return False, "outstanding volume limit"
        if side == "bid" and pos + resting_bid + volume > self.position_limit:
            return False, "position limit (bid)"
        if side == "ask" and pos - resting_ask - volume < -self.position_limit:
            return False, "position limit (ask)"
        return True, ""

    # ---------- connection ----------
    def connected(self) -> bool:
        try:
            return bool(self.e.is_connected())
        except Exception:
            return False

    def ensure_connected(self) -> bool:
        """Reconnect if the connection dropped (the server kicks us on errors / network blips)."""
        if self.connected():
            return True
        try:
            log.warning("not connected -> reconnecting")
            self.e.connect()
        except Exception as ex:
            log.warning("reconnect failed: %s", ex)
        return self.connected()

    # ---------- write (rate-limited, never raise) ----------
    def _call(self, what: str, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as ex:   # e.g. capnp KjException "would lead to a self-trade", or disconnected
            self.errors += 1
            log.warning("%s failed: %s", what, str(ex).splitlines()[0][:200])
            return None

    def _cancel_crossing_own(self, instrument: str, side: str, price: float) -> None:
        """The exchange rejects orders that would trade with our own resting orders (self-trade). Pull those first."""
        for oid, o in list(self.outstanding(instrument).items()):
            if (side == "bid" and o.side == "ask" and o.price <= price + 1e-9) or \
               (side == "ask" and o.side == "bid" and o.price >= price - 1e-9):
                self.delete(instrument, oid)

    def insert(self, instrument: str, side: str, price: float, volume: int, order_type: str = "limit"):
        try:
            ok, why = self.can_insert(instrument, side, volume)
            price = round(round(price / config.TICK) * config.TICK, 2)
            if ok:
                self._cancel_crossing_own(instrument, side, price)
        except Exception as ex:
            self.errors += 1
            log.warning("pre-trade check failed %s: %s", instrument, ex)
            return None
        if not ok:
            self.rejected += 1
            log.debug("blocked %s %s %s@%s: %s", instrument, side, volume, price, why)
            return None
        self.limiter.acquire()
        r = self._call(f"insert {instrument} {side} {volume}@{price}", self.e.insert_order,
                       instrument, price=price, volume=volume, side=side, order_type=order_type)
        if r is None:
            return None
        if not r.success:
            log.warning("insert failed %s %s %s@%s: %s", instrument, side, volume, price, r.error_reason)
            return None
        return r.order_id

    def amend(self, instrument: str, order_id: int, volume: int) -> bool:
        self.limiter.acquire()
        r = self._call(f"amend {instrument}", self.e.amend_order, instrument, order_id=order_id, volume=volume)
        return bool(r and r.success)

    def delete(self, instrument: str, order_id: int) -> bool:
        self.limiter.acquire()
        r = self._call(f"delete {instrument}", self.e.delete_order, instrument, order_id=order_id)
        return bool(r and r.success)

    def delete_all(self, instrument: str) -> None:
        # Unknown how the server counts delete_orders; charge one token per resting order to be safe.
        try:
            n = max(1, len(self.outstanding(instrument)))
        except Exception:
            n = 1
        self.limiter.acquire(n)
        self._call(f"delete_all {instrument}", self.e.delete_orders, instrument)

    def shutdown(self, instruments) -> None:
        """Cancel everything; survives a dropped connection (reconnects once, then gives up quietly)."""
        if not self.ensure_connected():
            log.warning("shutdown: not connected, resting orders may remain - check the Visualiser")
            return
        for s in instruments:
            self.delete_all(s)

    def flatten(self, instrument: str, max_slippage_ticks: int = 5) -> None:
        """Close the position with an IOC at a capped price."""
        try:
            pos = self.positions().get(instrument, 0)
            bid, ask = self.best(instrument)
        except Exception as ex:
            log.warning("flatten %s failed: %s", instrument, ex)
            return
        if pos > 0 and bid is not None:
            self.insert(instrument, "ask", bid - max_slippage_ticks * config.TICK, pos, "ioc")
        elif pos < 0 and ask is not None:
            self.insert(instrument, "bid", ask + max_slippage_ticks * config.TICK, -pos, "ioc")


def connect(mock: bool = False, **kwargs) -> SafeExchange:
    """Real exchange on the hackathon VS Code, mock otherwise. Remember: ONE connection per team."""
    if mock or not HAVE_OPTIBOOK:
        from .mock import MockExchange
        log.info("Using MockExchange (optibook not installed or --mock)")
        e = MockExchange(**kwargs)
    else:
        e = _OptibookExchange()
    e.connect()
    return SafeExchange(e)
