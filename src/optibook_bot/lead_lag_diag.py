"""Why did the lead-lag edge change? Rolling-window diagnostics + how our own fills are doing.

    python -m src.optibook_bot.lead_lag_diag                  # 15 min windows
    python -m src.optibook_bot.lead_lag_diag --window 10min

1) Per pair and window: corr(leader 1s return, follower 1s return k seconds later) for k = 0..4, and the
   contemporaneous beta. Edge alive = lag-1..3 corr high. Edge arbed away = lag corr falls while lag-0 rises.
2) Our fills (fills.csv): markout = mid h seconds later vs fill price, in ticks per share, split into
   aggressive (IOC takes, paid the spread) and passive (our quotes got hit). Negative passive markouts =
   faster traders pick off our quotes -> quoting loses money.
3) PnL change per window (pnl.csv).
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .explore import _read, freq_seconds
from .lead_lag import DEFAULT_PAIRS
from .lead_lag_backtest import make_grid


def rolling_lead_lag(micro: pd.DataFrame, pairs, window: str, max_lag: int = 4) -> pd.DataFrame:
    r = np.log(micro).diff()
    rows = []
    for start, w in r.groupby(pd.Grouper(freq=window)):
        if len(w) < 120:
            continue
        for l, f in pairs:
            if l not in w or f not in w:
                continue
            row = {"window": start.strftime("%H:%M"), "pair": f"{l}->{f}", "bars": len(w)}
            for k in range(max_lag + 1):
                row[f"lag{k}"] = w[l].corr(w[f].shift(-k))
            var = (w[l] ** 2).sum()
            row["beta_now"] = (w[l] * w[f]).sum() / var if var > 0 else np.nan
            row["vol_f_bp"] = w[f].std() * 1e4
            rows.append(row)
    return pd.DataFrame(rows)


def fill_markouts(fills: pd.DataFrame, grid: dict, window: str, horizons=(1, 5, 10)) -> pd.DataFrame:
    f = fills.copy()
    for c in ("price", "volume"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f = f.dropna(subset=["price", "volume"])
    mid = grid["mid"]
    freq_s = (mid.index[1] - mid.index[0]).total_seconds()
    rows = []
    for _, x in f.iterrows():
        if x.instrument not in mid:
            continue
        i = mid.index.searchsorted(x.ts) - 1
        if i < 0 or i >= len(mid):
            continue
        sign = 1 if x.side == "bid" else -1
        m0 = mid[x.instrument].iloc[i]
        row = {"ts": x.ts, "instrument": x.instrument, "volume": x.volume,
               "kind": "aggressive" if sign * (x.price - m0) > 0 else "passive"}
        for h in horizons:
            j = min(i + int(round(h / freq_s)), len(mid) - 1)
            row[f"mark{h}s"] = sign * (mid[x.instrument].iloc[j] - x.price) / config.TICK
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="exports")
    ap.add_argument("--window", default="15min")
    a = ap.parse_args()
    pd.set_option("display.width", 180); pd.set_option("display.max_rows", 200)
    folder = Path(a.folder)
    books = _read(folder, "books.csv")
    if books is None or books.empty:
        raise SystemExit(f"No {folder}/books.csv")
    grid = make_grid(books, "1s")
    window = f"{int(freq_seconds(a.window))}s"

    print(f"\n1) ROLLING LEAD-LAG ({a.window} windows, 1s bars). lag0 = same second, lag1..4 = follower later")
    ll = rolling_lead_lag(grid["micro"], DEFAULT_PAIRS, window)
    for pair, g in ll.groupby("pair", sort=False):
        print(f"\n  {pair}")
        print(g.drop(columns="pair").round(3).to_string(index=False))

    fills = _read(folder, "fills.csv")
    if fills is not None and not fills.empty:
        mk = fill_markouts(fills, grid, window)
        if not mk.empty:
            print("\n2) OUR FILLS: markout ticks/share (positive = we made money), by instrument and kind")
            agg = mk.groupby(["instrument", "kind"]).agg(fills=("volume", "size"), volume=("volume", "sum"),
                                                         mark1s=("mark1s", "mean"), mark5s=("mark5s", "mean"),
                                                         mark10s=("mark10s", "mean"))
            print(agg.round(3).to_string())
            mk["pnl5s"] = mk.mark5s * mk.volume * config.TICK
            by_w = mk.set_index("ts").groupby([pd.Grouper(freq=window), "kind"]).pnl5s.sum().unstack().round(1)
            by_w.index = by_w.index.strftime("%H:%M")
            print("\n   5s-markout PnL of our fills per window (currency)\n", by_w.to_string())

    pnl = _read(folder, "pnl.csv")
    if pnl is not None and not pnl.empty:
        p = pd.to_numeric(pnl.set_index("ts")["pnl"], errors="coerce").dropna()
        if len(p):
            w = p.resample(window).last().dropna()
            d = w.diff().round(1)
            d.index = d.index.strftime("%H:%M")
            print(f"\n3) PnL change per {a.window} window (bots that logged pnl.csv)\n", d.to_string())


if __name__ == "__main__":
    main()
