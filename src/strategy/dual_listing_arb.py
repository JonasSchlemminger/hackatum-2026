"""Cross-listing arbitrage: same asset trades on two books (e.g. A and A_dual).

If you can buy on one book below where you can sell on the other, take both legs (IOC).
Also gives a better fair value for the market maker: average the two mids.
"""
from __future__ import annotations
from src.exchange import Book, Order


def arb_orders(a: str, book_a: Book, b: str, book_b: Book, volume: int,
               min_edge: float = 0.05) -> list[Order]:
    if None in (book_a.ask, book_a.bid, book_b.ask, book_b.bid):
        return []
    if book_b.bid - book_a.ask > min_edge:      # buy A, sell B
        v = int(min(volume, book_a.ask_size, book_b.bid_size))
        return [Order(a, "bid", book_a.ask, v, "ioc"), Order(b, "ask", book_b.bid, v, "ioc")] if v else []
    if book_a.bid - book_b.ask > min_edge:      # buy B, sell A
        v = int(min(volume, book_b.ask_size, book_a.bid_size))
        return [Order(b, "bid", book_b.ask, v, "ioc"), Order(a, "ask", book_a.bid, v, "ioc")] if v else []
    return []


def combined_fair(book_a: Book, book_b: Book) -> float | None:
    mids = [m for m in (book_a.mid, book_b.mid) if m is not None]
    return sum(mids) / len(mids) if mids else None
