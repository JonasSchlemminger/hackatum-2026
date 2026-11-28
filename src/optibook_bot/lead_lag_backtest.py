"""Fit the lead-lag models on recorded books and pick IOC thresholds out of sample.

    python -m src.optibook_bot.lead_lag_backtest                     # exports/ -> results/lead_lag_params.json
    python -m src.optibook_bot.lead_lag_backtest --freq 250ms --delay 1 --pairs NVDA:SNDK

Steps per pair:
 1. Build a regular grid (default 250 ms) of microprice / best bid / best ask from books.csv.
 2. OLS on the first `--train` fraction: follower log-return over the next `horizon` seconds on the leader's
    last `lags` one-second returns and the follower's own last `own_lags` one-second returns.
 3. On the rest (out of sample): whenever fair - ask >= thr ticks, "buy" at the ask `delay` bars later
    (sell symmetric), with a cooldown; report markouts = mid h seconds later - fill price, in ticks.
    Markouts are after paying the spread, so a positive 5s markout is real edge if we can get the fill.
 4. Pick the threshold with the best total markout at the model horizon (>= --min-trades), refit on all data,
    save. Pairs with no profitable threshold get take_ticks=99 (takes off, quoting only).
Not simulated: passive quote fills, queue position, our own impact. Treat results as an upper bound and size small.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .explore import _read
from .lead_lag import DEFAULT_PAIRS, DEFAULT_PARAMS_FILE, PairModel, save_models

THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
MARKOUTS_S = (1, 3, 5, 10)
TAKES_OFF = 99.0


def microprice_frame(books: pd.DataFrame) -> pd.DataFrame:
    b = books.copy()
    for c in ("bid", "bid_vol", "ask", "ask_vol"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b = b.dropna(subset=["bid", "ask"])
    vol = b.bid_vol + b.ask_vol
    b["micro"] = np.where(vol > 0, (b.bid * b.ask_vol + b.ask * b.bid_vol) / vol.where(vol > 0, 1), (b.bid + b.ask) / 2)
    b["mid"] = (b.bid + b.ask) / 2
    return b


def make_grid(books: pd.DataFrame, freq: str = "250ms") -> dict[str, pd.DataFrame]:
    """{'micro','mid','bid','ask'} -> DataFrame(index=time grid, columns=instruments), forward-filled."""
    b = microprice_frame(books)
    out = {}
    for f in ("micro", "mid", "bid", "ask"):
        piv = b.pivot_table(index="ts", columns="instrument", values=f, aggfunc="last")
        out[f] = piv.resample(freq).last().ffill()
    first = max(out["micro"][c].first_valid_index() for c in out["micro"].columns)
    return {k: v.loc[first:] for k, v in out.items()}


def _bars(seconds: float, freq_s: float) -> int:
    return max(1, int(round(seconds / freq_s)))


def design(logm: pd.DataFrame, m: PairModel, freq_s: float) -> np.ndarray:
    """Feature matrix with exactly the bucket definition PairModel.features uses live."""
    sb = _bars(m.step, freq_s)
    cols = []
    for coefs, s in ((m.a, m.leader), (m.b, m.follower)):
        x = logm[s].to_numpy(float)
        for k in range(1, len(coefs) + 1):
            hi, lo = np.roll(x, (k - 1) * sb), np.roll(x, k * sb)
            c = hi - lo
            c[: k * sb] = np.nan
            cols.append(c)
    return np.column_stack(cols)


def target(logm: pd.DataFrame, follower: str, horizon_s: float, freq_s: float) -> np.ndarray:
    x = logm[follower].to_numpy(float)
    h = _bars(horizon_s, freq_s)
    y = np.full_like(x, np.nan)
    y[:-h] = x[h:] - x[:-h]
    return y


def fit_pair(logm: pd.DataFrame, leader: str, follower: str, lags: int = 5, own_lags: int = 3,
             step_s: float = 1.0, horizon_s: float = 5.0, freq_s: float = 0.25) -> PairModel:
    m = PairModel(leader, follower, a=[0.0] * lags, b=[0.0] * own_lags, step=step_s, horizon=horizon_s)
    X, y = design(logm, m, freq_s), target(logm, follower, horizon_s, freq_s)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) < 50:
        raise ValueError(f"not enough data to fit {leader}->{follower}: {len(y)} rows")
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    m.a, m.b = [float(c) for c in coef[:lags]], [float(c) for c in coef[lags:]]
    m.r2 = float(1 - resid.var() / y.var()) if y.var() > 0 else 0.0
    m.n = int(len(y))
    # contemporaneous 1-step beta for hedging
    sb = _bars(step_s, freq_s)
    rl = logm[leader].diff(sb).to_numpy(float)
    rf = logm[follower].diff(sb).to_numpy(float)
    ok = np.isfinite(rl) & np.isfinite(rf)
    m.beta_now = float((rl[ok] @ rf[ok]) / (rl[ok] @ rl[ok])) if (rl[ok] @ rl[ok]) > 0 else 0.0
    return m


def backtest_pair(grid: dict[str, pd.DataFrame], m: PairModel, freq_s: float, start: int = 0,
                  thresholds=THRESHOLDS, delay: int = 1, cooldown_s: float = 1.0) -> pd.DataFrame:
    """Out-of-sample IOC takes from bar `start` on. One row per threshold, markouts in ticks per share."""
    logm = np.log(grid["micro"])
    pred = design(logm, m, freq_s) @ np.array(list(m.a) + list(m.b))
    f = m.follower
    micro, mid = grid["micro"][f].to_numpy(float), grid["mid"][f].to_numpy(float)
    bid, ask = grid["bid"][f].to_numpy(float), grid["ask"][f].to_numpy(float)
    fair = micro * np.exp(pred)
    hs = [_bars(h, freq_s) for h in MARKOUTS_S]
    cd = _bars(cooldown_s, freq_s)
    n = len(mid)
    rows = []
    for thr in thresholds:
        buy = np.where(fair - ask >= thr * config.TICK - 1e-9)[0]
        sell = np.where(bid - fair >= thr * config.TICK - 1e-9)[0]
        marks = []
        for idx, sign in ((buy, 1), (sell, -1)):
            last = -10 ** 9
            for i in idx:
                j = i + delay
                if i < start or i - last < cd or j + max(hs) >= n:
                    continue
                last = i
                px = ask[j] if sign == 1 else bid[j]
                marks.append([sign * (mid[j + h] - px) / config.TICK for h in hs])
        mk = np.array(marks) if marks else np.zeros((0, len(hs)))
        row = {"thr_ticks": thr, "trades": len(mk)}
        for h, col in zip(MARKOUTS_S, mk.T if len(mk) else [[]] * len(hs)):
            row[f"mark{h}s"] = float(np.mean(col)) if len(col) else np.nan
        row["hit5s"] = float(np.mean(mk[:, MARKOUTS_S.index(5)] > 0)) if len(mk) else np.nan
        hcol = f"mark{min(MARKOUTS_S, key=lambda x: abs(x - m.horizon))}s"
        row["total_ticks"] = row[hcol] * len(mk) if len(mk) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def run(books: pd.DataFrame, pairs=DEFAULT_PAIRS, freq: str = "250ms", train: float = 0.5, delay: int = 1,
        min_trades: int = 10, verbose: bool = True, **fit_kw) -> list[PairModel]:
    grid = make_grid(books, freq)
    freq_s = pd.Timedelta(freq).total_seconds()
    logm = np.log(grid["micro"])
    split = int(len(logm) * train)
    if verbose:
        print(f"{len(logm)} bars of {freq} ({len(logm) * freq_s / 60:.0f} min); train on first {train:.0%}, test on rest")
    models = []
    for leader, follower in pairs:
        if leader not in logm or follower not in logm:
            print(f"skip {leader}->{follower}: not in data")
            continue
        m_train = fit_pair(logm.iloc[:split], leader, follower, freq_s=freq_s, **fit_kw)
        res = backtest_pair(grid, m_train, freq_s, start=split, delay=delay)
        good = res[(res.trades >= min_trades) & (res.total_ticks > 0)]
        best = float(good.loc[good.total_ticks.idxmax(), "thr_ticks"]) if len(good) else TAKES_OFF
        m = fit_pair(logm, leader, follower, freq_s=freq_s, **fit_kw)   # final coefficients use all data
        m.take_ticks = best
        models.append(m)
        if verbose:
            print(f"\n=== {leader} -> {follower}  (train r2={m_train.r2:.3f}, all-data r2={m.r2:.3f}, "
                  f"beta_now={m.beta_now:.2f})")
            print("   a (leader, 1s..):", np.round(m.a, 3), "  b (own):", np.round(m.b, 3))
            print(res.round(3).to_string(index=False))
            print(f"   -> take_ticks = {best}" + ("  (no profitable threshold: takes OFF, quote only)" if best == TAKES_OFF else ""))
    return models


def fit_from_folder(folder: str = "exports", **kw) -> list[PairModel]:
    books = _read(Path(folder), "books.csv")
    if books is None or books.empty:
        raise SystemExit(f"No {folder}/books.csv - record data first.")
    return run(books, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="exports")
    ap.add_argument("--out", default=DEFAULT_PARAMS_FILE)
    ap.add_argument("--freq", default="250ms")
    ap.add_argument("--train", type=float, default=0.5)
    ap.add_argument("--delay", type=int, default=1, help="bars between signal and fill (latency)")
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--lags", type=int, default=5)
    ap.add_argument("--own-lags", type=int, default=3)
    ap.add_argument("--pairs", nargs="*", default=None, help="e.g. NVDA:SNDK AVGO:NBIS")
    a = ap.parse_args()
    pd.set_option("display.width", 160)
    pairs = [tuple(x.upper().split(":")) for x in a.pairs] if a.pairs else DEFAULT_PAIRS
    models = fit_from_folder(a.folder, pairs=pairs, freq=a.freq, train=a.train, delay=a.delay,
                             horizon_s=a.horizon, lags=a.lags, own_lags=a.own_lags)
    save_models(models, a.out)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
