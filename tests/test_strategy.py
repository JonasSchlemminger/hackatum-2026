from src.exchange import Book
from src.risk import RiskLimits, allowed
from src.strategy.dual_listing_arb import arb_orders
from src.strategy.market_maker import MMParams, quotes


def test_quotes_skew_down_when_long():
    book = Book(99.9, 100.1, 10, 10)
    flat = quotes("X", book, 0, MMParams())
    long = quotes("X", book, 50, MMParams())
    assert long[0].price < flat[0].price


def test_no_bid_at_max_position():
    sides = [o.side for o in quotes("X", Book(99, 101, 1, 1), 100, MMParams())]
    assert sides == ["ask"]


def test_arb_detected():
    orders = arb_orders("A", Book(99, 100, 5, 5), "B", Book(100.5, 101, 5, 5), 3)
    assert [(o.instrument, o.side) for o in orders] == [("A", "bid"), ("B", "ask")]


def test_risk_blocks_breach():
    assert not allowed(98, "bid", 5, 0, RiskLimits(max_position=100))
