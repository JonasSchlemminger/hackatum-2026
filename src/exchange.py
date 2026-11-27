"""Thin adapter around the sponsor's exchange SDK.

Swap the body of LiveExchange for the real client (e.g. Optibook / IMC SDK) on day one;
everything else in the repo only talks to the Exchange interface below.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Book:
    bid: float | None
    ask: float | None
    bid_size: float = 0
    ask_size: float = 0

    @property
    def mid(self) -> float | None:
        if self.bid is None or self.ask is None:
            return None
        return (self.bid + self.ask) / 2

    @property
    def microprice(self) -> float | None:
        """Size-weighted mid: leans toward the side with less liquidity."""
        if self.mid is None or (self.bid_size + self.ask_size) == 0:
            return self.mid
        return (self.bid * self.ask_size + self.ask * self.bid_size) / (self.bid_size + self.ask_size)


@dataclass
class Order:
    instrument: str
    side: str  # "bid" or "ask"
    price: float
    volume: int
    kind: str = "limit"  # "limit" or "ioc"


class Exchange(Protocol):
    def book(self, instrument: str) -> Book: ...
    def position(self, instrument: str) -> int: ...
    def cancel_all(self, instrument: str) -> None: ...
    def send(self, order: Order) -> None: ...


@dataclass
class PaperExchange:
    """In-memory stand-in so the bot runs before you have credentials."""
    books: dict[str, Book] = field(default_factory=dict)
    positions: dict[str, int] = field(default_factory=dict)
    sent: list[Order] = field(default_factory=list)

    def book(self, instrument: str) -> Book:
        return self.books.get(instrument, Book(99.0, 101.0, 10, 10))

    def position(self, instrument: str) -> int:
        return self.positions.get(instrument, 0)

    def cancel_all(self, instrument: str) -> None:
        self.sent = [o for o in self.sent if o.instrument != instrument]

    def send(self, order: Order) -> None:
        self.sent.append(order)
