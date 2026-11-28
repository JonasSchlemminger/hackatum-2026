"""Look for edge in recorded data (exports/*.csv written by the recorder / market maker).

    python -m src.optibook_bot.explore --folder exports [--plot]

Prints, per question, the numbers you need to decide which strategy to build:
 1. Spreads & volatility  -> where is market making worth it? (wide spread vs. low vol = good)
 2. Return correlations   -> which stocks move together (hedge / pairs / factor)?
 3. Lead-lag              -> does stock A's move predict B's next move? (cross-stock signal)
 4. Trade-flow            -> who trades (bot names) and does aggressor imbalance predict returns?
 5. News reactions        -> how far and how fast do prices move after posts, by sentiment?
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .news import score


def _read(folder: Path, name: str) -> pd.DataFrame | None:
    p = folder / name
    if not p.exists():
        return None
    df = pd.read_csv(p, header=0)
    df = df.rename(columns={df.columns[0]: "ts"})
    df = df[df["ts"] != df.columns[0]]                # drop repeated header rows
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601", errors="coerce")
    return df.dropna(subset=["ts"])


def mids(books: pd.DataFrame, freq: str = "1s") -> pd.DataFrame:
    b = books.copy()
    for c in ("bid", "ask"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b["mid"] = (b.bid + b.ask) / 2
    m = b.pivot_table(index="ts", columns="instrument", values="mid", aggfunc="last")
    return m.resample(freq).last().ffill().dropna(how="all")


def spread_table(books: pd.DataFrame) -> pd.DataFrame:
    b = books.copy()
    b["spread_ticks"] = (pd.to_numeric(b.ask) - pd.to_numeric(b.bid)) / config.TICK
    return b.groupby("instrument").spread_ticks.describe()[["mean", "50%", "min", "max"]].round(2)


def lead_lag(rets: pd.DataFrame, max_lag: int = 5) -> pd.DataFrame:
    """corr(leader return at t, follower return at t+lag); top pairs by |corr|."""
    rows = []
    for a in rets.columns:
        for b in rets.columns:
            if a == b:
                continue
            for k in range(1, max_lag + 1):
                c = rets[a].corr(rets[b].shift(-k))
                if np.isfinite(c):
                    rows.append((a, b, k, c))
    df = pd.DataFrame(rows, columns=["leader", "follower", "lag", "corr"])
    return df.reindex(df["corr"].abs().sort_values(ascending=False).index).head(15).round(3)


def freq_seconds(freq: str) -> float:
    """'250ms' / '1s' / '2min' -> seconds. Plain parser: pd.Timedelta triggers numpy 'generic unit' warnings on some versions."""
    m = re.fullmatch(r"\s*([\d.]+)\s*(ms|s|sec|min|m)?\s*", str(freq))
    if not m:
        raise ValueError(f"cannot parse frequency {freq!r}")
    unit = {"ms": 1e-3, "s": 1.0, "sec": 1.0, "min": 60.0, "m": 60.0, None: 1.0}[m.group(2)]
    return float(m.group(1)) * unit


def fwd_return(series: pd.Series, n: int) -> pd.Series:
    """series[t+n]/series[t] - 1 on plain numpy arrays (no index/timedelta arithmetic -> no numpy warnings)."""
    v = series.to_numpy(dtype=float)
    out = np.full_like(v, np.nan)
    if 0 < n < len(v):
        out[:-n] = v[n:] / v[:-n] - 1
    return pd.Series(out, index=series.index)


def flow_table(ticks: pd.DataFrame, m: pd.DataFrame, horizon: str = "5s", freq: str = "1s") -> pd.DataFrame:
    t = ticks.copy()
    t["volume"] = pd.to_numeric(t.volume, errors="coerce")
    t["signed"] = np.where(t.aggressor == "bid", t.volume, -t.volume)
    n = max(1, int(round(freq_seconds(horizon) / freq_seconds(freq))))   # bars, not seconds
    out = []
    for s, g in t.groupby("instrument"):
        if s not in m:
            continue
        flow = g.set_index("ts").signed.resample(freq).sum().reindex(m.index, fill_value=0)
        fwd = fwd_return(m[s], n)
        out.append((s, len(g), flow.corr(fwd)))
    return pd.DataFrame(out, columns=["instrument", "n_trades", f"flow->ret{horizon} corr"]).round(3)


def news_table(feeds: pd.DataFrame, m: pd.DataFrame, horizons=(1, 5, 30, 120)) -> pd.DataFrame:
    rows = []
    for _, r in feeds.iterrows():
        tick = str(r.get("tickers", "") or "")
        if not tick or tick == "nan":
            continue
        sent = score(str(r.post))
        for s in tick.split("|"):
            if s not in m:
                continue
            i = m.index.searchsorted(r.ts)
            if i >= len(m):
                continue
            p0 = m[s].iloc[i]
            row = {"instrument": s, "sentiment": sent, "post": str(r.post)[:60]}
            for h in horizons:
                j = min(i + h, len(m) - 1)
                row[f"ret_{h}s_bp"] = (m[s].iloc[j] / p0 - 1) * 1e4
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="exports")
    ap.add_argument("--freq", default="1s")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    folder = Path(a.folder)
    pd.set_option("display.width", 160)

    books = _read(folder, "books.csv")
    if books is None or books.empty:
        raise SystemExit(f"No {folder}/books.csv yet - run the recorder or market maker first.")
    m = mids(books, a.freq)
    rets = np.log(m).diff().dropna(how="all")
    Path("results").mkdir(exist_ok=True)

    print(f"\n{len(m)} {a.freq} bars, {m.index[0]} -> {m.index[-1]}")
    print("\n1) SPREAD (ticks)  - wide + stable = market-making opportunity\n", spread_table(books))
    print("\n   VOL (bp per bar)\n", (rets.std() * 1e4).round(2).to_string())
    corr = rets.corr().round(2)
    print("\n2) RETURN CORRELATION\n", corr)
    corr.to_csv("results/return_corr.csv")
    if len(rets) < 300:
        print(f"\n   WARNING: only {len(rets)} bars - correlations below are noise. Record >= 30 min first.")
    print("\n3) LEAD-LAG (top 15)  - |corr| > ~0.1 with many bars is worth a closer look\n", lead_lag(rets))

    ticks = _read(folder, "ticks.csv")
    if ticks is not None and not ticks.empty:
        print("\n4) TRADE FLOW\n", flow_table(ticks, m, freq=a.freq))
        names = pd.concat([ticks.buyer, ticks.seller]).value_counts().head(10)
        print("\n   most active counterparties\n", names.to_string())

    feeds = _read(folder, "feeds.csv")
    if feeds is not None and not feeds.empty:
        nt = news_table(feeds, m)
        if not nt.empty:
            nt.to_csv("results/news_reactions.csv", index=False)
            nt["dir"] = np.sign(nt.sentiment)
            print("\n5) NEWS REACTION (mean bp, signed by our sentiment)\n",
                  nt.groupby("dir")[[c for c in nt.columns if c.startswith("ret_")]].agg(["mean", "count"]).round(1))
            print("   -> if |ret| grows from 1s to 30s, there is time to trade after the post")
        print(f"\n   {len(feeds)} posts recorded; unmatched posts mean ALIASES in config.py need extending")

    if a.plot:
        import matplotlib.pyplot as plt
        (m / m.iloc[0]).plot(figsize=(11, 5), title="normalised mids")
        plt.savefig("results/mids.png", dpi=120)
        print("\nsaved results/mids.png")


if __name__ == "__main__":
    main()
