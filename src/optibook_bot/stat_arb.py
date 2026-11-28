"""Statistical arbitrage: mean reversion of the log-price spread of correlated pairs.

    spread_t = log A_t - beta_t * log B_t        beta_t = rolling OLS of log A on log B over `window` seconds
    z_t      = (spread_t - rolling mean) / rolling std      (stats from bars before t: no look-ahead)
    |z| > z_in  -> enter: short the rich leg, buy the cheap leg (A: `size` shares, B: size*beta*P_A/P_B shares)
    |z| < z_out -> exit;  |z| > z_stop -> stop out.  All trades are IOC at the opposite best (we pay the spread).

    python -m src.optibook_bot.stat_arb                 # backtest on exports/ -> results/stat_arb_params.json
    python -m src.optibook_bot.stat_arb --pairs AVGO:NBIS

Live: run as an add-on inside the lead-lag bot (one connection):  lead_lag ... --stat-arb AVGO:NBIS
Only pairs the backtest marked enabled (net positive after costs in BOTH halves of the data) trade, unless
--stat-arb-force. Stat-arb stocks must not overlap the lead-lag pairs (it owns the whole position in its stocks).
"""
from __future__ import annotations
import argparse
import json
import logging
import math
from collections import deque
from pathlib import Path

import numpy as np

from . import config

log = logging.getLogger("statarb")

DEFAULT_PAIRS = [("CRWV", "MU"), ("NBIS", "AVGO"), ("SNDK", "NVDA")]
DEFAULT_FILE = "results/stat_arb_params.json"
WINDOWS_S = (300, 900, 1800)
Z_INS = (1.5, 2.0, 2.5, 3.0)
Z_OUT, Z_STOP = 0.5, 4.0


# ----------------------------------------------------------------------------- signal (shared by backtest + live)
def rolling_z(la: np.ndarray, lb: np.ndarray, window: int):
    """beta and z per bar t from bars [t-window, t-1] only (identical math to z_live). NaN until enough history."""
    import pandas as pd
    A, B = pd.Series(la).shift(1), pd.Series(lb).shift(1)
    r = lambda x: x.rolling(window).mean()
    ma, mb = r(A), r(B)
    va, vb, cab = r(A * A) - ma ** 2, r(B * B) - mb ** 2, r(A * B) - ma * mb
    beta = cab / vb.where(vb > 1e-14)
    mean_s = ma - beta * mb
    var_s = (va + beta ** 2 * vb - 2 * beta * cab) * window / (window - 1)
    sd = np.sqrt(var_s.clip(lower=0))
    z = (pd.Series(la) - beta * pd.Series(lb) - mean_s) / sd.where(sd > 1e-12)
    return beta.to_numpy(), z.to_numpy()


def z_live(la: list, lb: list):
    """Same as rolling_z for the last bar of the given histories (len = window + 1)."""
    a, b = np.asarray(la[:-1]), np.asarray(lb[:-1])
    var = b.var()
    if var <= 1e-14:
        return None, None
    beta = ((a * b).mean() - a.mean() * b.mean()) / var
    s_hist = a - beta * b
    sd = s_hist.std(ddof=1)
    if sd <= 1e-12:
        return beta, None
    return beta, (la[-1] - beta * lb[-1] - s_hist.mean()) / sd


# ----------------------------------------------------------------------------- backtest
def backtest_pair(grid, a: str, b: str, window: int, z_in: float, z_out: float = Z_OUT, z_stop: float = Z_STOP,
                  size: int = 5, delay: int = 1):
    """1s grid. Returns dict with net PnL (paying spreads), gross (at mid), trades and PnL by half."""
    micro, mid, bid, ask = grid["micro"], grid["mid"], grid["bid"], grid["ask"]
    la, lb = np.log(micro[a].to_numpy(float)), np.log(micro[b].to_numpy(float))
    beta, z = rolling_z(la, lb, window)
    ma, mb = mid[a].to_numpy(float), mid[b].to_numpy(float)
    ba, aa, bb, ab = (bid[a].to_numpy(float), ask[a].to_numpy(float), bid[b].to_numpy(float), ask[b].to_numpy(float))
    n = len(z)
    pos, qa, qb = 0, 0, 0
    cash = cash_mid = 0.0
    trades = 0
    half = n // 2
    pnl_at_half = None
    for i in range(n - delay):
        if i == half:
            pnl_at_half = cash + qa * ma[i] + qb * mb[i]
        zi = z[i]
        if not np.isfinite(zi) or not np.isfinite(beta[i]):
            continue
        j = i + delay
        want = pos
        if pos == 0 and abs(zi) > z_in and abs(zi) < z_stop:
            want = -1 if zi > 0 else 1                     # z>0: A rich vs B -> short A, long B
        elif pos != 0 and (abs(zi) < z_out or abs(zi) > z_stop or (pos == -1 and zi < 0) or (pos == 1 and zi > 0)):
            want = 0
        if want == pos:
            continue
        if want != 0:
            ta = want * size
            tb = -want * int(round(size * beta[i] * ma[i] / mb[i]))
        else:
            ta = tb = 0
        da, db = ta - qa, tb - qb
        cash -= da * (aa[j] if da > 0 else ba[j]) + db * (ab[j] if db > 0 else bb[j])
        cash_mid -= da * ma[j] + db * mb[j]
        qa, qb, pos = ta, tb, want
        trades += 1
    end = cash + qa * ma[-1] + qb * mb[-1]
    gross = cash_mid + qa * ma[-1] + qb * mb[-1]
    h1 = pnl_at_half if pnl_at_half is not None else 0.0
    return {"pair": f"{a}/{b}", "window_s": window, "z_in": z_in, "trades": trades, "gross": round(gross, 1),
            "net": round(end, 1), "net_1st_half": round(h1, 1), "net_2nd_half": round(end - h1, 1)}


def backtest_pair_passive(grid, a: str, b: str, window: int, z_in: float, z_out: float = Z_OUT,
                          z_stop: float = Z_STOP, size: int = 5, delay: int = 1, max_wait: int = 10):
    """Leg A rests a limit order at its own best (joins the queue, re-joins each second); leg B is hedged by IOC
    `delay` s after A fills. Conservative fill rule (we are last in the queue): a resting bid at p fills only when the
    market trades through it, i.e. best bid < p or best ask <= p on a later bar (mirror for asks), at price p.
    Entries not filled within `max_wait` s are cancelled; exits not filled within `max_wait` s cross both legs."""
    micro, mid, bid, ask = grid["micro"], grid["mid"], grid["bid"], grid["ask"]
    la, lb = np.log(micro[a].to_numpy(float)), np.log(micro[b].to_numpy(float))
    beta, z = rolling_z(la, lb, window)
    ma, mb = mid[a].to_numpy(float), mid[b].to_numpy(float)
    ba, aa, bb, ab = (bid[a].to_numpy(float), ask[a].to_numpy(float), bid[b].to_numpy(float), ask[b].to_numpy(float))
    n = len(z)
    pos, qa, qb = 0, 0, 0
    cash = 0.0
    trades = fills = expired = 0
    half, h1 = n // 2, None
    order = None      # dict(want, ta, tb, price, since)
    i = 0
    while i < n - delay - 1:
        if i == half and h1 is None:
            h1 = cash + qa * ma[i] + qb * mb[i]
        zi = z[i]
        if order is not None:
            da = order["ta"] - qa
            p = order["price"]
            filled = (da > 0 and (ba[i] < p - 1e-9 or aa[i] <= p + 1e-9)) or (da < 0 and (aa[i] > p + 1e-9 or ba[i] >= p - 1e-9))
            if filled:
                j = i + delay
                db = order["tb"] - qb
                cash -= da * p + db * (ab[j] if db > 0 else bb[j])
                qa, qb, pos = order["ta"], order["tb"], order["want"]
                trades += 1; fills += 1; order = None
            elif i - order["since"] >= max_wait:
                if order["want"] == 0:     # must get out: cross both legs
                    j = i + delay
                    da, db = -qa, -qb
                    cash -= da * (aa[j] if da > 0 else ba[j]) + db * (ab[j] if db > 0 else bb[j])
                    qa = qb = pos = 0
                    trades += 1
                expired += 1; order = None
            else:                          # re-join the (possibly moved) best price
                order["price"] = ba[i] if da > 0 else aa[i]
            i += 1
            continue
        if np.isfinite(zi) and np.isfinite(beta[i]):
            want = pos
            if pos == 0 and z_in < abs(zi) < z_stop:
                want = -1 if zi > 0 else 1
            elif pos != 0 and (abs(zi) < z_out or abs(zi) > z_stop or pos * zi > 0):
                want = 0
            if want != pos:
                ta = want * size
                tb = -want * int(round(size * beta[i] * ma[i] / mb[i])) if want else 0
                j = i + delay
                order = {"want": want, "ta": ta, "tb": tb, "price": ba[j] if ta - qa > 0 else aa[j], "since": j}
                i = j
                continue
        i += 1
    end = cash + qa * ma[-1] + qb * mb[-1]
    h1 = h1 if h1 is not None else 0.0
    return {"pair": f"{a}/{b}", "window_s": window, "z_in": z_in, "trades": trades, "passive_fills": fills,
            "expired": expired, "net": round(end, 1), "net_1st_half": round(h1, 1), "net_2nd_half": round(end - h1, 1)}


def run(books, pairs=DEFAULT_PAIRS, size: int = 5, delay: int = 1, verbose: bool = True, passive: bool = False):
    import pandas as pd
    from .lead_lag_backtest import make_grid
    grid = make_grid(books, "1s")
    if verbose:
        print(f"{len(grid['micro'])} 1s bars ({len(grid['micro']) / 60:.0f} min); size {size}, fills at the opposite best "
              f"{delay}s after the signal; net = after paying spreads, gross = at mid")
    chosen = []
    for a, b in pairs:
        if a not in grid["micro"] or b not in grid["micro"]:
            continue
        bt = backtest_pair_passive if passive else backtest_pair
        rows = [bt(grid, a, b, w, zi, size=size, delay=delay) for w in WINDOWS_S for zi in Z_INS]
        df = pd.DataFrame(rows)
        ok = df[(df.trades >= 6) & (df.net_1st_half > 0) & (df.net_2nd_half > 0)]
        best = ok.loc[ok.net.idxmax()] if len(ok) else df.loc[df.net.idxmax()]
        enabled = bool(len(ok))
        chosen.append({"a": a, "b": b, "window_s": int(best.window_s), "z_in": float(best.z_in), "z_out": Z_OUT,
                       "z_stop": Z_STOP, "enabled": enabled and not passive, "passive_backtest_ok": enabled and passive, "net": float(best.net), "trades": int(best.trades)})
        if verbose:
            print(f"\n=== {a}/{b}")
            print(df.drop(columns="pair").to_string(index=False))
            print(f"   -> window {int(best.window_s)}s, z_in {best.z_in}: "
                  + (("PASSIVE OK (net positive in both halves; not live yet)" if passive else "ENABLED (net positive in both halves)") if enabled else "DISABLED (no setting is net positive in both halves)"))
    return chosen


# ----------------------------------------------------------------------------- live add-on
class StatArb:
    """Call step(now, books) about every loop; it samples once per second and trades IOC toward target positions."""

    def __init__(self, ex, specs: list[dict], size: int = 5, max_order: int = 20, dry_run: bool = False):
        self.ex, self.specs, self.size, self.max_order, self.dry_run = ex, specs, size, max_order, dry_run
        self.hist = {(s["a"], s["b"]): (deque(maxlen=s["window_s"] + 1), deque(maxlen=s["window_s"] + 1)) for s in specs}
        self.state = {(s["a"], s["b"]): 0 for s in specs}
        self.target: dict[str, int] = {}
        self.last_sample = -1e9
        self.trades = 0
        self.stocks = sorted({x for s in specs for x in (s["a"], s["b"])})

    def _decide(self, spec, books, micros):
        key = (spec["a"], spec["b"])
        ha, hb = self.hist[key]
        ha.append(math.log(micros[spec["a"]])); hb.append(math.log(micros[spec["b"]]))
        if len(ha) < ha.maxlen:
            return
        beta, z = z_live(list(ha), list(hb))
        if z is None:
            return
        pos = self.state[key]
        want = pos
        if pos == 0 and spec["z_in"] < abs(z) < spec["z_stop"]:
            want = -1 if z > 0 else 1
        elif pos != 0 and (abs(z) < spec["z_out"] or abs(z) > spec["z_stop"] or pos * z > 0):
            want = 0
        if want != pos:
            log.info("STATARB %s/%s z=%.2f beta=%.2f %d -> %d", spec["a"], spec["b"], z, beta, pos, want)
            self.state[key] = want
            pa, pb = micros[spec["a"]], micros[spec["b"]]
            self.target[spec["a"]] = want * self.size
            self.target[spec["b"]] = -want * int(round(self.size * beta * pa / pb))

    def step(self, now: float, books: dict, micros: dict) -> None:
        if now - self.last_sample >= 1.0:
            self.last_sample = now
            for spec in self.specs:
                if spec["a"] in micros and spec["b"] in micros:
                    self._decide(spec, books, micros)
        if not self.target:
            return
        pos = self.ex.positions()
        for s, tgt in self.target.items():
            tgt = max(-config.POSITION_LIMIT + 5, min(config.POSITION_LIMIT - 5, tgt))
            diff = tgt - pos.get(s, 0)
            if diff == 0 or s not in books:
                continue
            side, lvl = ("bid", books[s].asks[0]) if diff > 0 else ("ask", books[s].bids[0])
            vol = int(min(abs(diff), lvl.volume, self.max_order))
            if vol <= 0:
                continue
            log.info("STATARB IOC %s %s %d @ %.2f%s", s, side, vol, lvl.price, " (dry-run)" if self.dry_run else "")
            if not self.dry_run and self.ex.insert(s, side, lvl.price, vol, "ioc") is not None:
                self.trades += 1


def load_specs(path: str = DEFAULT_FILE) -> list[dict]:
    return json.loads(Path(path).read_text())


def main():
    from .explore import _read
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="exports")
    ap.add_argument("--out", default=DEFAULT_FILE)
    ap.add_argument("--size", type=int, default=5)
    ap.add_argument("--delay", type=int, default=1, help="seconds between signal and fill")
    ap.add_argument("--pairs", nargs="*", default=None, help="e.g. CRWV:MU NBIS:AVGO")
    ap.add_argument("--passive", action="store_true",
                    help="backtest only: leg A rests at its best (earns the spread), leg B hedged by IOC on fill")
    a = ap.parse_args()
    import pandas as pd
    pd.set_option("display.width", 160)
    books = _read(Path(a.folder), "books.csv")
    if books is None or books.empty:
        raise SystemExit(f"No {a.folder}/books.csv")
    pairs = [tuple(x.upper().split(":")) for x in a.pairs] if a.pairs else DEFAULT_PAIRS
    specs = run(books, pairs, size=a.size, delay=a.delay, passive=a.passive)
    if a.passive:
        print("\n(passive is backtest-only: nothing saved. Tell Claude if a pair is net positive in both halves.)")
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(specs, indent=2))
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
