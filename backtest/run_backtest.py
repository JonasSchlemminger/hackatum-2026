"""Tiny event-driven backtest on a synthetic (or recorded) mid-price series.

Fill model: our bid fills if the next mid trades below it, our ask if above. Crude, but
enough to compare parameter sets. Expect NEGATIVE PnL on a pure random walk:
you only get filled when price moves through you (adverse selection). That is the lesson -
edge has to come from a better fair value (arb, news, NAV), not from quoting alone. Replace `load_prices` with recorded book data.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.exchange import Book
from src.strategy.market_maker import MMParams, quotes


def load_prices(n: int = 5_000, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(100 + np.cumsum(rng.normal(0, 0.05, n)))


def run(prices: pd.Series, p: MMParams) -> pd.DataFrame:
    cash, pos, rows = 0.0, 0, []
    for t in range(len(prices) - 1):
        mid, nxt = prices.iloc[t], prices.iloc[t + 1]
        book = Book(mid - 0.05, mid + 0.05, 10, 10)
        for o in quotes("X", book, pos, p):
            if o.side == "bid" and nxt <= o.price:
                pos += o.volume; cash -= o.volume * o.price
            elif o.side == "ask" and nxt >= o.price:
                pos -= o.volume; cash += o.volume * o.price
        rows.append((t, pos, cash + pos * nxt))
    return pd.DataFrame(rows, columns=["t", "position", "pnl"])


def summary(df: pd.DataFrame) -> dict:
    r = df.pnl.diff().fillna(0)
    dd = (df.pnl - df.pnl.cummax()).min()
    sharpe = r.mean() / r.std() * np.sqrt(len(r)) if r.std() > 0 else 0.0
    return {"final_pnl": round(float(df.pnl.iloc[-1]), 2), "max_drawdown": round(float(dd), 2),
            "sharpe_like": round(float(sharpe), 2), "max_abs_pos": int(df.position.abs().max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    prices = load_prices()
    for hs in (0.05, 0.10, 0.20):
        for skew in (0.0, 0.002, 0.01):
            df = run(prices, MMParams(half_spread=hs, skew_per_lot=skew))
            print(f"half_spread={hs:<5} skew={skew:<6}", summary(df))
    if args.plot:
        import matplotlib.pyplot as plt
        df = run(prices, MMParams())
        Path("results").mkdir(exist_ok=True)
        df.plot(x="t", y=["pnl", "position"], subplots=True, figsize=(9, 5))
        plt.savefig("results/pnl_baseline.png", dpi=120)


if __name__ == "__main__":
    main()
