"""Do price jumps revert or continue? And can we trade them after costs?

    python -m src.optibook_bot.jumps                 # exports/ -> tables
    python -m src.optibook_bot.jumps --min-ticks 5 10 20

A) Single stock: a jump = mid moved >= J ticks within 1 s (10 s cooldown per stock). For each jump, the move
   over the next H seconds in the jump direction (continuation > 0, reversion < 0), and two IOC strategies that
   enter 250 ms after the jump at the opposite best and exit H seconds later at the opposite best (spread paid twice):
   FADE (trade against the jump) and FOLLOW (with it). Net ticks per share.
B) Pair dislocation: the pair spread's z-score (rolling hedge ratio, see stat_arb) jumps by >= dz within 2 s
   to |z| >= z_min -> trade the spread back (buy the cheap leg, sell the rich leg, IOC), exit after H seconds.
   Net currency for size 5, both legs' spreads paid.
A setting is worth trading only if net > 0 in BOTH halves of the data with enough events.
"""
from __future__ import annotations
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .explore import _read
from .lead_lag_backtest import make_grid
from .stat_arb import DEFAULT_PAIRS, rolling_z

HORIZONS_S = (1, 5, 15, 30, 60)
log = logging.getLogger("disloc")


def jump_events(mid: np.ndarray, j_ticks: float, bars_1s: int, cooldown: int):
    d = np.full_like(mid, np.nan)
    d[bars_1s:] = mid[bars_1s:] - mid[:-bars_1s]
    out, last = [], -10 ** 9
    for i in np.where(np.abs(d) >= j_ticks * config.TICK - 1e-9)[0]:
        if i - last >= cooldown:
            out.append((i, np.sign(d[i]), abs(d[i]) / config.TICK))
            last = i
    return out


def single_stock(grid, freq_s: float, j_list) -> pd.DataFrame:
    mid, bid, ask = grid["mid"], grid["bid"], grid["ask"]
    b1, n = int(round(1 / freq_s)), len(mid)
    rows = []
    for J in j_list:
        for s in mid.columns:
            m, bi, ai = mid[s].to_numpy(float), bid[s].to_numpy(float), ask[s].to_numpy(float)
            for i, sign, size in jump_events(m, J, b1, 10 * b1):
                j = i + 1
                for H in HORIZONS_S:
                    k = j + int(round(H / freq_s))
                    if k >= n:
                        continue
                    cont = sign * (m[k] - m[i]) / config.TICK
                    follow = (sign * (bi[k] - ai[j]) if sign > 0 else (bi[j] - ai[k])) / config.TICK
                    fade = ((bi[j] - ai[k]) if sign > 0 else (bi[k] - ai[j])) / config.TICK
                    rows.append({"J": J, "stock": s, "i": i, "half": 1 if i < n // 2 else 2, "jump_ticks": size,
                                 "H": H, "cont": cont, "follow": follow, "fade": fade})
    return pd.DataFrame(rows)


def summarize_single(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    g = df.groupby(["J", "H"])
    out = g.agg(events=("i", "size"), avg_jump=("jump_ticks", "mean"), cont=("cont", "mean"),
                follow=("follow", "mean"), fade=("fade", "mean"))
    for strat in ("follow", "fade"):
        h = df.groupby(["J", "H", "half"])[strat].mean().unstack()
        out[f"{strat}_h1"], out[f"{strat}_h2"] = h.get(1), h.get(2)
    return out.round(2)


def pair_dislocations(grid1s, pairs, window=300, dz_list=(2.0, 3.0), z_min=3.0, size=5) -> pd.DataFrame:
    micro, mid, bid, ask = grid1s["micro"], grid1s["mid"], grid1s["bid"], grid1s["ask"]
    n = len(micro)
    rows = []
    for a, b in pairs:
        if a not in micro or b not in micro:
            continue
        beta, z = rolling_z(np.log(micro[a].to_numpy(float)), np.log(micro[b].to_numpy(float)), window)
        ma, mb = mid[a].to_numpy(float), mid[b].to_numpy(float)
        ba, aa, bb, ab = bid[a].to_numpy(float), ask[a].to_numpy(float), bid[b].to_numpy(float), ask[b].to_numpy(float)
        dz = np.full(n, np.nan); dz[2:] = z[2:] - z[:-2]
        for DZ in dz_list:
            last = -10 ** 9
            for i in np.where((np.abs(dz) >= DZ) & (np.abs(z) >= z_min))[0]:
                if i - last < 10 or not np.isfinite(beta[i]):
                    continue
                last = i
                want = -1 if z[i] > 0 else 1                  # z>0: A rich -> short A, long B
                qa, qb = want * size, -want * int(round(size * beta[i] * ma[i] / mb[i]))
                j = i + 1
                for H in HORIZONS_S:
                    k = j + H
                    if k >= n:
                        continue
                    pa_in = aa[j] if qa > 0 else ba[j]; pa_out = ba[k] if qa > 0 else aa[k]
                    pb_in = ab[j] if qb > 0 else bb[j]; pb_out = bb[k] if qb > 0 else ab[k]
                    net = qa * (pa_out - pa_in) + qb * (pb_out - pb_in)
                    gross = qa * (ma[k] - ma[j]) + qb * (mb[k] - mb[j])
                    rows.append({"pair": f"{a}/{b}", "dz": DZ, "H": H, "i": i, "half": 1 if i < n // 2 else 2,
                                 "net": net, "gross": gross})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    out = df.groupby(["pair", "dz", "H"]).agg(events=("i", "size"), gross=("gross", "mean"), net=("net", "mean"))
    h = df.groupby(["pair", "dz", "H", "half"]).net.sum().unstack()
    out["net_sum_h1"], out["net_sum_h2"] = h.get(1), h.get(2)
    return out.round(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default="exports")
    ap.add_argument("--min-ticks", type=float, nargs="*", default=[5, 10, 20])
    a = ap.parse_args()
    pd.set_option("display.width", 180); pd.set_option("display.max_rows", 300)
    books = _read(Path(a.folder), "books.csv")
    if books is None or books.empty:
        raise SystemExit(f"No {a.folder}/books.csv")
    grid = make_grid(books, "250ms")
    df = single_stock(grid, 0.25, a.min_ticks)
    print(f"A) SINGLE-STOCK JUMPS (>= J ticks in 1 s). cont = ticks moved further in the jump direction after H s;"
          f"\n   follow/fade = net ticks/share of an IOC trade 250 ms after the jump, exit after H s (spread paid twice)")
    if df.empty:
        print("   no jumps found")
    else:
        print(summarize_single(df).to_string())
        print("\n   jumps per stock:", df[df.H == 1].groupby(["J", "stock"]).size().unstack(fill_value=0).to_string())
    print("\nB) PAIR DISLOCATIONS (z jumps >= dz in 2 s to |z| >= 3; trade the spread back with IOC, size 5, net currency)")
    pr = pair_dislocations(make_grid(books, "1s"), DEFAULT_PAIRS)
    print(pr.to_string() if not pr.empty else "   none found")


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------------- live: pair dislocation trader
class Dislocation:
    """Live version of section B for one pair (A, B): sample microprices once per second, z from the last `window`
    seconds (same math as the backtest). When z jumps >= dz within 2 s to |z| >= z_min: IOC the spread back
    (A: size shares, B: hedge size*beta*P_A/P_B, opposite sign), hold `hold_s` seconds, then IOC the same
    quantities back. Trades are deltas on top of whatever other strategies hold, so position sharing is safe;
    SafeExchange still enforces +-100 / outstanding limits and pulls our own crossing quotes (no self-trades)."""

    def __init__(self, ex, a: str, b: str, window: int = 300, dz: float = 3.0, z_min: float = 3.0,
                 hold_s: float = 30.0, size: int = 5, cooldown_s: float = 10.0, dry_run: bool = False):
        from collections import deque
        self.ex, self.a, self.b = ex, a, b
        self.window, self.dz, self.z_min, self.hold_s, self.size = window, dz, z_min, hold_s, size
        self.cooldown_s, self.dry_run = cooldown_s, dry_run
        self.ha, self.hb = deque(maxlen=window + 1), deque(maxlen=window + 1)
        self.zs = deque(maxlen=3)
        self.last_sample = -1e9
        self.open = None          # dict(qa, qb, until)
        self.last_entry = -1e9
        self.trades = 0
        self.stocks = [a, b]

    def _ioc(self, s, qty, books):
        if qty == 0 or s not in books:
            return 0
        side, lvl = ("bid", books[s].asks[0]) if qty > 0 else ("ask", books[s].bids[0])
        vol = int(min(abs(qty), max(lvl.volume, 0)))
        if vol <= 0:
            return 0
        log.info("DISLOC IOC %s %s %d @ %.2f%s", s, side, vol, lvl.price, " (dry-run)" if self.dry_run else "")
        if self.dry_run:
            return int(np.sign(qty)) * vol
        before = self.ex.positions().get(s, 0)
        if self.ex.insert(s, side, lvl.price, vol, "ioc") is None:
            return 0
        self.trades += 1
        # record what actually filled (an IOC can miss if the book moved); never assume more than we got
        got = self.ex.positions().get(s, 0) - before
        return got if np.sign(got) == np.sign(qty) else 0

    def step(self, now: float, books: dict, micros: dict) -> None:
        import math
        from .stat_arb import z_live
        if self.open and now >= self.open["until"]:
            ga = self._ioc(self.a, -self.open["qa"], books)
            gb = self._ioc(self.b, -self.open["qb"], books)
            self.open["qa"] += ga; self.open["qb"] += gb
            if self.open["qa"] == 0 and self.open["qb"] == 0:
                log.info("DISLOC exit %s/%s done", self.a, self.b)
                self.open = None
            else:
                self.open["until"] = now + 0.5        # retry the remainder shortly
        if now - self.last_sample < 1.0 or self.a not in micros or self.b not in micros:
            return
        self.last_sample = now
        self.ha.append(math.log(micros[self.a])); self.hb.append(math.log(micros[self.b]))
        if len(self.ha) < self.ha.maxlen:
            return
        beta, z = z_live(list(self.ha), list(self.hb))
        if z is None or beta is None:
            return
        self.zs.append(z)
        if self.open or len(self.zs) < 3 or now - self.last_entry < self.cooldown_s:
            return
        if abs(z - self.zs[0]) >= self.dz and abs(z) >= self.z_min:
            want = -1 if z > 0 else 1
            qa = want * self.size
            qb = -want * int(round(self.size * beta * micros[self.a] / micros[self.b]))
            log.info("DISLOC %s/%s z %.2f -> %.2f beta=%.2f: %s %d %s, %s %d %s", self.a, self.b, self.zs[0], z, beta,
                     "buy" if qa > 0 else "sell", abs(qa), self.a, "buy" if qb > 0 else "sell", abs(qb), self.b)
            self.last_entry = now
            ga, gb = self._ioc(self.a, qa, books), self._ioc(self.b, qb, books)
            if ga or gb:
                self.open = {"qa": ga, "qb": gb, "until": now + self.hold_s}
