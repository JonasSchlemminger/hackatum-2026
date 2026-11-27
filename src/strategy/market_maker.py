"""Baseline market maker: quote around fair value, skew by inventory.

v0 of almost every hackathon trading bot. Improve the fair value (arb leg, news signal,
ETF NAV) rather than over-tuning the quoting.
"""
from __future__ import annotations
from dataclasses import dataclass
from src.exchange import Book, Order


@dataclass
class MMParams:
    half_spread: float = 0.10   # distance from fair value to each quote
    size: int = 5               # volume per quote
    max_position: int = 100     # hard limit from the exchange rules
    skew_per_lot: float = 0.002 # price shift per unit of inventory
    tick: float = 0.10


def round_to_tick(price: float, tick: float) -> float:
    return round(round(price / tick) * tick, 10)


def quotes(instrument: str, book: Book, position: int, p: MMParams,
           fair: float | None = None) -> list[Order]:
    fair = fair if fair is not None else book.microprice
    if fair is None:
        return []
    # Long inventory -> shift both quotes down to sell more / buy less.
    center = fair - p.skew_per_lot * position
    bid = round_to_tick(center - p.half_spread, p.tick)
    ask = round_to_tick(center + p.half_spread, p.tick)
    if bid >= ask:
        ask = bid + p.tick

    orders = []
    buy_room = p.max_position - position
    sell_room = p.max_position + position
    if buy_room > 0:
        orders.append(Order(instrument, "bid", bid, min(p.size, buy_room)))
    if sell_room > 0:
        orders.append(Order(instrument, "ask", ask, min(p.size, sell_room)))
    return orders
