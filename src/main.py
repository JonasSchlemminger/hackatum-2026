"""Main loop. `python -m src.main --dry-run` runs against the paper exchange."""
from __future__ import annotations
import argparse
import logging
import time

from src.exchange import PaperExchange
from src.risk import RiskLimits, allowed
from src.strategy.market_maker import MMParams, quotes

log = logging.getLogger("bot")
INSTRUMENTS = ["ASSET_A"]  # replace with the challenge's instruments


def step(ex, params: MMParams, limits: RiskLimits, pnl: float = 0.0) -> None:
    for inst in INSTRUMENTS:
        book, pos = ex.book(inst), ex.position(inst)
        ex.cancel_all(inst)
        for o in quotes(inst, book, pos, params):
            if allowed(pos, o.side, o.volume, pnl, limits):
                ex.send(o)
        log.info("%s pos=%s mid=%s", inst, pos, book.mid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--sleep", type=float, default=0.2)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    ex = PaperExchange()  # TODO: LiveExchange(...) from .env when not --dry-run
    params, limits = MMParams(), RiskLimits()
    for _ in range(args.steps):
        step(ex, params, limits)
        time.sleep(args.sleep)
    log.info("orders sent: %d", len(ex.sent))


if __name__ == "__main__":
    main()
