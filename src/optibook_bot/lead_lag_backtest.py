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
 4. Pick the threshold with the best total markout at the model horizon among those with >= --min-trades
    trades and >= --min-hit winners, refit on all data, save. Pairs with none get take_ticks=99 (quote only).
 If ticks.csv exists, a variant with the follower's signed trade flow (last --flow-lags seconds) is also fitted
 and kept when it backtests better.
Not simulated: passive quote fills, queue position, our own impact. Treat results as an upper bound and size small.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .explore import _read, freq_seconds
from .lead_lag import DEFAULT_PAIRS, DEFAULT_PARAMS_FILE, TAKES_OFF, PairModel, save_models

THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
MARKOUTS_S = (1, 3, 5, 10)


def microprice_frame(books: pd.DataFrame) -> pd.DataFrame:
    b = books.copy()
    for c in ("bid", "bid_vol", "ask", "ask_vol"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b = b.dropna(subset=["bid", "ask"])
    b["ts"] = pd.to_datetime(b.ts, utc=True).astype("datetime64[ns, UTC]")   # coarse (s) resolution breaks 250ms resampling
    vol = b.bid_vol + b.ask_vol
    b["micro"] = np.where(vol > 0, (b.bid * b.ask_vol + b.ask * b.bid_vol) / vol.where(vol > 0, 1), (b.bid + b.ask) / 2)
    b["mid"] = (b.bid + b.ask) / 2
    return b


def make_grid(books: pd.DataFrame, freq: str = "250ms", ticks: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """{'micro','mid','bid','ask'[,'cumflow']} -> DataFrame(index=time grid, columns=instruments), forward-filled.
    cumflow = cumulative signed aggressor volume (buy - sell) from ticks.csv."""
    b = microprice_frame(books)
    out = {}
    for f in ("micro", "mid", "bid", "ask"):
        piv = b.pivot_table(index="ts", columns="instrument", values=f, aggfunc="last")
        out[f] = piv.resample(freq).last().ffill()
    first = max(out["micro"][c].first_valid_index() for c in out["micro"].columns)
    out = {k: v.loc[first:] for k, v in out.items()}
    if ticks is not None and not ticks.empty:
        t = ticks.copy()
        t["ts"] = pd.to_datetime(t.ts, utc=True).astype("datetime64[ns, UTC]")
        t["volume"] = pd.to_numeric(t.volume, errors="coerce").fillna(0)
        t["signed"] = np.where(t.aggressor == "bid", t.volume, -t.volume)
        flow = t.pivot_table(index="ts", columns="instrument", values="signed", aggfunc="sum").resample(freq).sum()
        idx = out["micro"].index
        flow = flow.reindex(idx.union(flow.index)).fillna(0).cumsum().reindex(idx).ffill().fillna(0)
        out["cumflow"] = flow.reindex(columns=out["micro"].columns, fill_value=0.0)
    return out


def _bars(seconds: float, freq_s: float) -> int:
    return max(1, int(round(seconds / freq_s)))


def design(logm: pd.DataFrame, m: PairModel, freq_s: float, cumflow: pd.DataFrame | None = None) -> np.ndarray:
    """Feature matrix with exactly the bucket definition PairModel.features uses live."""
    sb = _bars(m.step, freq_s)
    cols = []
    series = [(m.a, logm[m.leader]), (m.b, logm[m.follower])]
    if m.c:
        series.append((m.c, cumflow[m.follower]))
    for coefs, ser in series:
        x = ser.to_numpy(float)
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
             step_s: float = 1.0, horizon_s: float = 5.0, freq_s: float = 0.25,
             cumflow: pd.DataFrame | None = None, flow_lags: int = 0) -> PairModel:
    if cumflow is None:
        flow_lags = 0
    m = PairModel(leader, follower, a=[0.0] * lags, b=[0.0] * own_lags, c=[0.0] * flow_lags,
                  step=step_s, horizon=horizon_s)
    X, y = design(logm, m, freq_s, cumflow), target(logm, follower, horizon_s, freq_s)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) < 50:
        raise ValueError(f"not enough data to fit {leader}->{follower}: {len(y)} rows")
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    coef = [float(c) for c in coef]
    m.a, m.b, m.c = coef[:lags], coef[lags:lags + own_lags], coef[lags + own_lags:]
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
    pred = design(logm, m, freq_s, grid.get("cumflow")) @ np.array(list(m.a) + list(m.b) + list(m.c))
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


def oos_r2(grid, m: PairModel, freq_s: float, start: int) -> float:
    """Out-of-sample R^2 of a model fitted before bar `start` (negative = worse than predicting 0)."""
    logm = np.log(grid["micro"])
    pred = design(logm, m, freq_s, grid.get("cumflow")) @ np.array(list(m.a) + list(m.b) + list(m.c))
    y = target(logm, m.follower, m.horizon, freq_s)
    ok = np.isfinite(pred) & np.isfinite(y)
    ok[:start] = False
    return float(1 - ((y[ok] - pred[ok]) ** 2).sum() / (y[ok] ** 2).sum()) if ok.any() and (y[ok] ** 2).sum() > 0 else 0.0


def pick_threshold(res: pd.DataFrame, min_trades: int, min_hit: float) -> float:
    """Best total markout among thresholds with enough trades AND a majority of winners
    (a few lucky outliers must not decide it)."""
    good = res[(res.trades >= min_trades) & (res.total_ticks > 0) & (res.hit5s >= min_hit)]
    return float(good.loc[good.total_ticks.idxmax(), "thr_ticks"]) if len(good) else TAKES_OFF


def run(books: pd.DataFrame, pairs=DEFAULT_PAIRS, freq: str = "250ms", train: float = 0.5, delay: int = 1,
        min_trades: int = 20, min_hit: float = 0.5, min_r2: float = 0.02, flow_only: bool = False, ticks: pd.DataFrame | None = None, flow_lags: int = 2,
        verbose: bool = True, **fit_kw) -> list[PairModel]:
    grid = make_grid(books, freq, ticks)
    freq_s = freq_seconds(freq)
    logm = np.log(grid["micro"])
    cumflow = grid.get("cumflow")
    split = int(len(logm) * train)
    if verbose:
        print(f"{len(logm)} bars of {freq} ({len(logm) * freq_s / 60:.0f} min); train on first {train:.0%}, test on rest"
              + ("; trade flow available" if cumflow is not None else "; no ticks.csv -> no flow signal"))
    variants = [0] + ([flow_lags] if cumflow is not None and flow_lags > 0 else [])
    if flow_only:
        if cumflow is None:
            raise SystemExit("--flow-only needs exports/ticks.csv")
        variants = [flow_lags]
        fit_kw = {**fit_kw, "lags": 0, "own_lags": 0}
    models = []
    for leader, follower in pairs:
        if leader not in logm or follower not in logm:
            print(f"skip {leader}->{follower}: not in data")
            continue
        tried = []
        for fl in variants:
            cf = cumflow.iloc[:split] if cumflow is not None else None
            m_train = fit_pair(logm.iloc[:split], leader, follower, freq_s=freq_s, cumflow=cf, flow_lags=fl, **fit_kw)
            res = backtest_pair(grid, m_train, freq_s, start=split, delay=delay)
            r2t = oos_r2(grid, m_train, freq_s, split)
            thr = pick_threshold(res, min_trades, min_hit) if r2t > min_r2 else TAKES_OFF
            score = float(res.loc[res.thr_ticks == thr, "total_ticks"].iloc[0]) if thr != TAKES_OFF else 0.0
            tried.append((score, -fl, fl, m_train, res, thr, r2t))
        score, _, fl, m_train, res, best, r2_test = max(tried, key=lambda x: (x[0], x[1]))
        m = fit_pair(logm, leader, follower, freq_s=freq_s, cumflow=cumflow, flow_lags=fl, **fit_kw)  # all data
        m.take_ticks = best
        m.r2_test = r2_test
        models.append(m)
        if verbose:
            print(f"\n=== {leader} -> {follower}  (r2 train={m_train.r2:.3f}, test={r2_test:.3f}, all={m.r2:.3f}; "
                  f"beta_now={m.beta_now:.2f})")
            if len(tried) > 1:
                for sc, _, f_, mt, _, th, r2t in tried:
                    print(f"   variant flow_lags={f_}: test r2={r2t:.3f}, take_ticks={th}, total={sc:.1f} ticks/share"
                          + ("   <- chosen" if f_ == fl else ""))
            print("   a (leader, 1s..):", np.round(m.a, 3), "  b (own):", np.round(m.b, 3),
                  "  flow:", [f"{x:.2e}" for x in m.c])
            print(res.round(3).to_string(index=False))
            if r2_test <= min_r2:
                print(f"   -> take_ticks = {best}  (out-of-sample r2 {r2_test:.3f} <= {min_r2}: relationship unstable, "
                      "takes OFF, quote only)")
            else:
                print(f"   -> take_ticks = {best}" + (f"  (no threshold with >= {min_trades} trades and hit >= {min_hit:.0%}: "
                                                       "takes OFF, quote only)" if best == TAKES_OFF else ""))
    return models


def fit_from_folder(folder: str = "exports", **kw) -> list[PairModel]:
    books = _read(Path(folder), "books.csv")
    if books is None or books.empty:
        raise SystemExit(f"No {folder}/books.csv - record data first.")
    return run(books, ticks=_read(Path(folder), "ticks.csv"), **kw)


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
    ap.add_argument("--flow-lags", type=int, default=2, help="seconds of follower trade flow to try as a feature (0 = off)")
    ap.add_argument("--min-trades", type=int, default=20)
    ap.add_argument("--min-hit", type=float, default=0.5, help="min share of winning takes (5s) to enable takes")
    ap.add_argument("--min-r2", type=float, default=0.02, help="min out-of-sample r2 to enable takes")
    ap.add_argument("--flow-only", action="store_true",
                    help="model = follower's own signed trade flow only (no leader); use with --out results/flow_params.json")
    ap.add_argument("--pairs", nargs="*", default=None, help="e.g. NVDA:SNDK AVGO:NBIS")
    a = ap.parse_args()
    pd.set_option("display.width", 160)
    pairs = [tuple(x.upper().split(":")) for x in a.pairs] if a.pairs else DEFAULT_PAIRS
    models = fit_from_folder(a.folder, pairs=pairs, freq=a.freq, train=a.train, delay=a.delay,
                             horizon_s=a.horizon, lags=a.lags, own_lags=a.own_lags,
                             flow_lags=a.flow_lags, min_trades=a.min_trades, min_hit=a.min_hit, min_r2=a.min_r2, flow_only=a.flow_only)
    save_models(models, a.out)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
