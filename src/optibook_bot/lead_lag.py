"""Lead-lag strategy: trade the slow follower when its leader has already moved.

Measured on ~1h of live data (1s bars): NVDA->SNDK (lag 2-3s), AVGO->NBIS (lag 1-2s), MU->CRWV (lag 1-2s).

Model (per pair, fitted by OLS in lead_lag_backtest.py on exports/books.csv):
    predicted follower log-return over the next `horizon` seconds
        = sum_k a_k * leader return in second k ago  +  sum_k b_k * follower return in second k ago
    fair(follower) = microprice(follower) * exp(prediction)
The follower's own lags (b) cancel the part of the leader's move the follower has already copied.

Trading, per follower:
  * TAKE: IOC buy at the best ask when fair - ask >= take_ticks (sell symmetric), with a cooldown and max position.
  * QUOTE (optional): one bid and one ask around fair (+ inventory skew), never crossing the book;
    a side is only requoted when its price moved >= 1 tick.
  * HEDGE (optional): hold -beta_now * pos_follower * P_f / P_l shares of the leader (IOC to adjust).

    python -m src.optibook_bot.lead_lag_backtest           # fit + pick thresholds -> results/lead_lag_params.json
    python -m src.optibook_bot.lead_lag --dry-run          # live, log signals only
    python -m src.optibook_bot.lead_lag                    # live trading
    python -m src.optibook_bot.lead_lag --mock --seconds 300
"""
from __future__ import annotations
import argparse
import bisect
import datetime
from collections import deque
import json
import logging
import signal
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config
from .client import SafeExchange, connect
from .market_maker import microprice, round_tick

log = logging.getLogger("leadlag")

DEFAULT_PAIRS = [("NVDA", "SNDK"), ("AVGO", "NBIS"), ("MU", "CRWV")]
DEFAULT_PARAMS_FILE = "results/lead_lag_params.json"
TAKES_OFF = 99.0                       # take_ticks value meaning "no IOC takes for this pair"


# ----------------------------------------------------------------------------- model
@dataclass
class PairModel:
    leader: str
    follower: str
    a: list = field(default_factory=list)   # leader coefficients, a[0] = most recent `step` seconds
    b: list = field(default_factory=list)   # follower own-lag coefficients
    c: list = field(default_factory=list)   # follower signed trade flow (aggressor buy - sell volume) per bucket
    step: float = 1.0                       # seconds per lag bucket
    horizon: float = 4.0                    # prediction horizon in seconds
    beta_now: float = 0.0                   # contemporaneous log-return beta (hedge ratio)
    r2: float = 0.0
    n: int = 0
    take_ticks: float | None = None         # picked by the backtest; CLI --take-ticks overrides (unless OFF)
    r2_test: float | None = None            # out-of-sample r2 from the backtest / last rolling refit

    def features(self, lead_at, foll_at, t: float, flow_at=None):
        """Bucket differences of `value_at(t)` callables: log prices for leader/follower, cumulative signed
        volume for flow. None if history is too short."""
        out = []
        series = [(self.a, lead_at), (self.b, foll_at)]
        if self.c:
            series.append((self.c, flow_at or (lambda _t: 0.0)))
        for coefs, at in series:
            for k in range(1, len(coefs) + 1):
                x1, x0 = at(t - (k - 1) * self.step), at(t - k * self.step)
                if x1 is None or x0 is None:
                    return None
                out.append(x1 - x0)
        return out

    def predict(self, lead_at, foll_at, t: float, flow_at=None) -> float | None:
        x = self.features(lead_at, foll_at, t, flow_at)
        if x is None:
            return None
        return sum(c * v for c, v in zip(list(self.a) + list(self.b) + list(self.c), x))


def save_models(models: list[PairModel], path: str = DEFAULT_PARAMS_FILE) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(m) for m in models], indent=2))


def load_models(path: str = DEFAULT_PARAMS_FILE) -> list[PairModel]:
    return [PairModel(**d) for d in json.loads(Path(path).read_text())]


class History:
    """Time series of log prices; `at(t)` = last value at or before t."""

    def __init__(self, keep_s: float = 30.0):
        self.keep, self.t, self.v = keep_s, [], []

    def add(self, t: float, price: float | None) -> None:
        if price is None or price <= 0:
            return
        self.t.append(t); self.v.append(math.log(price))
        if len(self.t) > 4000:                        # trim occasionally, keep `keep` seconds
            i = bisect.bisect_left(self.t, t - self.keep)
            del self.t[:i], self.v[:i]

    def at(self, t: float) -> float | None:
        i = bisect.bisect_right(self.t, t) - 1
        return self.v[i] if i >= 0 else None


class FlowHistory:
    """Cumulative signed aggressor volume; `at(t)` = cumulative at or before t (0 before the first trade)."""

    def __init__(self):
        self.t, self.v = [], []

    def add(self, t: float, signed_volume: float) -> None:
        if signed_volume:
            self.t.append(t); self.v.append((self.v[-1] if self.v else 0.0) + signed_volume)

    def at(self, t: float) -> float:
        i = bisect.bisect_right(self.t, t) - 1
        return self.v[i] if i >= 0 else 0.0


def signed_volume(ticks) -> float:
    return float(sum(t.volume if t.aggressor_side == "bid" else -t.volume for t in ticks or []))


# ----------------------------------------------------------------------------- strategy
@dataclass
class Params:
    take_ticks: float | None = None  # IOC when fair is beyond the opposite best by this many ticks (None = per-pair from backtest)
    take_size: int = 10
    cooldown_s: float = 1.0          # min time between takes on the same follower+side
    quote: bool = True
    half_spread_ticks: float = 1.0
    join: bool = False               # experimental: floor/ceil quotes (with --half-spread 0.5 = join the best). Lost money at size 20.
    quote_size: int = 5
    quote_sizes: dict = field(default_factory=dict)   # per-stock override, e.g. {"CRWV": 8}
    skew_ticks_per_100: float = 3.0  # quotes shift down this many ticks at +100 position
    max_pos: int = 80                # no new risk beyond this (exchange limit is 100)
    hedge: bool = False
    hedge_min: int = 5               # only re-hedge when the leader is off target by >= this many shares
    dry_run: bool = False            # compute + log signals, send nothing
    loop_sleep: float = 0.1
    record_every_s: float = 0.0      # >0: write exports / poll ticks at most this often (keeps a fast loop cheap)
    pull_ticks: float = 0.0          # >0: when the leader moves >= this many ticks within pull_window_s, cancel the
    pull_window_s: float = 0.5       #     follower quote on the side about to be sniped (leader up -> pull ask)
    pull_cooldown_s: float = 1.5     #     and keep it off this long
    rolling: bool = False            # refit on recent data while running
    rolling_window_s: float = 1200   # fit on the last 20 min ...
    refit_every_s: float = 180       # ... every 3 min; first 2/3 train, last 1/3 decides whether takes are on
    rolling_min_trades: int = 8
    rolling_min_hit: float = 0.5
    rolling_min_r2: float = 0.02


class LeadLag:
    def __init__(self, ex: SafeExchange, models: list[PairModel], p: Params, record: bool = True, clock=time.time,
                 quote_only=()):
        self.ex, self.models, self.p, self.clock = ex, models, p, clock
        followers = {m.follower for m in models}
        self.quote_only = [s for s in quote_only if s not in followers]   # quoted around plain microprice
        self.stocks = sorted({m.leader for m in models} | followers | set(self.quote_only))
        self.hist = {s: History() for s in self.stocks}
        self.flow = {s: FlowHistory() for s in self.stocks}
        self.resting: dict[tuple[str, str], tuple[int, float]] = {}
        self.last_take: dict[tuple[str, str], float] = {}
        self.signals = 0
        self.takes = 0
        self.last_fair: dict[str, float] = {}
        self.pulled: dict[tuple[str, str], float] = {}   # (stock, side) -> quote blocked until this time
        self.pulls = 0
        self._now = 0.0
        self.pinned: set[str] = set()
        self.last_keys: dict[str, tuple] = {}
        self.last_record = -1e9
        self.step_ms: list[float] = []           # loop timing for the status line
        self.take_age_ms: list[float] = []       # exchange book timestamp -> our IOC send            # followers whose model the rolling refit must not replace
        self.book_rows: deque = deque()          # (ts, instrument, bid, bid_vol, ask, ask_vol) for rolling refits
        self.last_refit = clock()
        if record:
            from .recorder import Recorder
            self.rec = Recorder(ex.e)
        else:
            self.rec = None

    def take_threshold(self, m: PairModel) -> float:
        if m.take_ticks is not None and m.take_ticks >= TAKES_OFF:
            return TAKES_OFF                      # the backtest / rolling refit switched takes off: respect it
        return self.p.take_ticks if self.p.take_ticks is not None else (m.take_ticks or 0.3)

    # --- rolling refit ---
    def refit(self, books, now=None) -> None:
        """Refit all pairs on `books` (DataFrame like books.csv); takes only where the last third backtests well."""
        from .lead_lag_backtest import run
        pairs = [(m.leader, m.follower) for m in self.models if m.follower not in self.pinned]
        if not pairs:
            return
        try:
            new = run(books, pairs=pairs, freq="250ms", train=2 / 3, min_trades=self.p.rolling_min_trades,
                      min_hit=self.p.rolling_min_hit, min_r2=self.p.rolling_min_r2, flow_lags=0, verbose=False)
        except Exception as ex:
            log.warning("rolling refit failed, keeping old models: %s", ex)
            return
        by_pair = {(m.leader, m.follower): m for m in new}
        self.models = [by_pair.get((m.leader, m.follower), m) for m in self.models]
        for m in [x for x in self.models if x.follower not in self.pinned]:
            lag = 1 + max(range(len(m.a)), key=lambda k: abs(m.a[k])) if m.a else 0
            log.info("REFIT %s->%s main lag %ds, r2 test=%.3f -> %s", m.leader, m.follower, lag,
                     m.r2_test if m.r2_test is not None else float("nan"),
                     "takes OFF" if (m.take_ticks or 0) >= TAKES_OFF else f"takes ON at {m.take_ticks} ticks")

    def _maybe_refit(self, now) -> None:
        cutoff = now - self.p.rolling_window_s
        while self.book_rows and self.book_rows[0][0] < cutoff:
            self.book_rows.popleft()
        if now - self.last_refit < self.p.refit_every_s or not self.book_rows:
            return
        self.last_refit = now
        if now - self.book_rows[0][0] < 0.5 * self.p.rolling_window_s:
            return                                # not enough history yet
        import pandas as pd
        df = pd.DataFrame(list(self.book_rows), columns=["ts", "instrument", "bid", "bid_vol", "ask", "ask_vol"])
        df["ts"] = pd.to_datetime(df.ts, unit="s", utc=True)
        self.refit(df, now)

    # --- pieces ---
    def _take(self, s, side, price, avail, pos, now, book=None):
        if now - self.last_take.get((s, side), -1e9) < self.p.cooldown_s:
            return pos
        room = self.p.max_pos - pos if side == "bid" else self.p.max_pos + pos
        vol = int(min(self.p.take_size, avail, room))
        if vol <= 0:
            return pos
        self.signals += 1
        self.last_take[(s, side)] = now
        age = None
        ts = getattr(book, "timestamp", None)
        if ts is not None and hasattr(ts, "timestamp"):
            age = (time.time() - ts.timestamp()) * 1e3      # exchange book time -> now (includes clock skew)
            self.take_age_ms.append(age); del self.take_age_ms[:-500]
        log.info("TAKE %s %s %d @ %.2f%s%s", s, side, vol, price, " (dry-run)" if self.p.dry_run else "",
                 f" book_age={age:.0f}ms" if age is not None else "")
        if self.p.dry_run:
            return pos
        if self.ex.insert(s, side, price, vol, "ioc") is not None:
            self.takes += 1
            pos = self.ex.positions().get(s, 0)
        return pos

    def _sync_side(self, s, side, target, live_ids):
        cur = self.resting.get((s, side))
        if cur and cur[0] not in live_ids:
            self.resting.pop((s, side)); cur = None
        if cur and target is not None and abs(cur[1] - target) < config.TICK / 2:
            return
        if cur:
            self.ex.delete(s, cur[0]); self.resting.pop((s, side))
        if target is None:
            return
        oid = self.ex.insert(s, side, target, self.p.quote_sizes.get(s, self.p.quote_size))
        if oid is not None:
            self.resting[(s, side)] = (oid, target)

    def _quote(self, s, fair, book, pos):
        center = fair - self.p.skew_ticks_per_100 * config.TICK * pos / 100
        hs = self.p.half_spread_ticks * config.TICK
        if self.p.join:   # floor bids / ceil asks
            bid = round_tick(math.floor((center - hs) / config.TICK + 1e-6) * config.TICK)
            ask = round_tick(math.ceil((center + hs) / config.TICK - 1e-6) * config.TICK)
        else:             # original behaviour (the one that made money): nearest tick
            bid, ask = round_tick(center - hs), round_tick(center + hs)
        bid = min(bid, round_tick(book.asks[0].price - config.TICK))
        ask = max(ask, round_tick(book.bids[0].price + config.TICK))
        if self.pulled.get((s, "bid"), -1e9) > self._now:
            bid = None
        if self.pulled.get((s, "ask"), -1e9) > self._now:
            ask = None
        live = set(self.ex.outstanding(s).keys())
        self._sync_side(s, "bid", bid if bid is not None and pos < self.p.max_pos else None, live)
        self._sync_side(s, "ask", ask if ask is not None and pos > -self.p.max_pos else None, live)

    def _update_pulls(self, m: PairModel, now: float, micros: dict) -> None:
        """Leader jumped -> the follower quote on that side is stale and about to be sniped: pull it."""
        if self.p.pull_ticks <= 0 or m.leader not in micros:
            return
        h = self.hist[m.leader]
        l1, l0 = h.at(now), h.at(now - self.p.pull_window_s)
        if l1 is None or l0 is None:
            return
        dp = (l1 - l0) * micros[m.leader]
        if abs(dp) < self.p.pull_ticks * config.TICK - 1e-9:
            return
        side = "ask" if dp > 0 else "bid"
        key = (m.follower, side)
        if self.pulled.get(key, -1e9) <= now:
            self.pulls += 1
            log.info("PULL %s %s (%s moved %+.2f)", m.follower, side, m.leader, dp)
        self.pulled[key] = now + self.p.pull_cooldown_s

    def _hedge(self, positions, micros):
        targets: dict[str, float] = {}
        for m in self.models:
            pf, pl = micros.get(m.follower), micros.get(m.leader)
            if pf and pl:
                targets[m.leader] = targets.get(m.leader, 0.0) - m.beta_now * positions.get(m.follower, 0) * pf / pl
        for s, tgt in targets.items():
            tgt = max(-self.p.max_pos, min(self.p.max_pos, round(tgt)))
            diff = tgt - positions.get(s, 0)
            if abs(diff) < self.p.hedge_min:
                continue
            bid, ask = self.ex.best(s)
            side, px = ("bid", ask) if diff > 0 else ("ask", bid)
            if px is None:
                continue
            log.info("HEDGE %s %s %d @ %.2f%s", s, side, abs(diff), px, " (dry-run)" if self.p.dry_run else "")
            if not self.p.dry_run:
                self.ex.insert(s, side, px, min(abs(diff), 20), "ioc")

    # --- main loop body ---
    def step(self):
        t_start = time.perf_counter()
        now = self.clock()
        self._now = now
        if now - self.last_record >= self.p.record_every_s:
            self.last_record = now
            if self.rec:
                snap = self.rec.snapshot(self.ex.e)
                ticks, own = snap.get("ticks", {}), snap.get("own_trade_ids", set())
            else:
                ticks = {s: self.ex.e.poll_new_trade_ticks(s) for s in self.stocks}
                own = {getattr(t, "trade_id", None) for s in self.stocks for t in self.ex.e.poll_new_trades(s)}
            # our own trades must not feed the flow signal (else our IOC buys look like buy flow -> buy more)
            ticks = {s: [t for t in v if getattr(t, "trade_id", None) not in own] for s, v in ticks.items()}
            for s in self.stocks:
                self.flow[s].add(now, signed_volume(ticks.get(s)))
        books, micros = {}, {}
        for s in self.stocks:
            b = self.ex.book(s)
            if b is None or not b.bids or not b.asks:
                continue
            books[s], micros[s] = b, microprice(b)
            key = (b.bids[0].price, b.bids[0].volume, b.asks[0].price, b.asks[0].volume)
            if key != self.last_keys.get(s):      # store history only on change: a fast loop stays cheap
                self.last_keys[s] = key
                self.hist[s].add(now, micros[s])
                if self.p.rolling:
                    self.book_rows.append((now, s, *key))
        if self.p.rolling:
            self._maybe_refit(now)
        positions = self.ex.positions()
        for m in self.models:
            s = m.follower
            if s not in books:
                continue
            self._update_pulls(m, now, micros)
            pred = m.predict(self.hist[m.leader].at, self.hist[s].at, now, self.flow[s].at)
            if pred is None:                      # not enough history yet: quote around microprice, no takes
                if self.p.quote and not self.p.dry_run:
                    self._quote(s, micros[s], books[s], positions.get(s, 0))
                continue
            fair = micros[s] * math.exp(pred)
            self.last_fair[s] = fair
            book, pos, thr = books[s], positions.get(s, 0), self.take_threshold(m) * config.TICK
            ask, bid = book.asks[0], book.bids[0]
            if fair - ask.price >= thr:
                pos = self._take(s, "bid", ask.price, ask.volume, pos, now, book)
            elif bid.price - fair >= thr:
                pos = self._take(s, "ask", bid.price, bid.volume, pos, now, book)
            if self.p.quote and not self.p.dry_run:
                self._quote(s, fair, book, pos)
        if self.p.quote and not self.p.dry_run:
            for s in self.quote_only:
                if s in books:
                    self._quote(s, micros[s], books[s], positions.get(s, 0))
        if self.p.hedge:
            self._hedge(self.ex.positions(), micros)
        self.step_ms.append((time.perf_counter() - t_start) * 1e3)
        del self.step_ms[:-2000]

    def shutdown(self):
        self.ex.shutdown(self.stocks)


# ----------------------------------------------------------------------------- CLI
def _mock_models(ex, seconds: int = 3000, pairs=DEFAULT_PAIRS) -> list[PairModel]:
    """Fit on a fresh mock simulation (one step = one second) so --mock works without exports."""
    import pandas as pd
    from .lead_lag_backtest import fit_pair
    from .mock import MockExchange
    sim = MockExchange(seed=99, links=ex.e.links, half_spread_ticks=ex.e.half_spread_ticks)
    rows = []
    for _ in range(seconds):
        sim.step()
        rows.append({s: microprice(sim.get_last_price_book(s)) for s in config.STOCKS})
    logm = pd.DataFrame(rows, index=pd.date_range("2026-01-01", periods=seconds, freq="1s")).apply(lambda c: c.map(math.log))
    return [fit_pair(logm, l, f, freq_s=1.0) for l, f in pairs]


def _on_sigterm(*_):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)   # a 2nd pkill must not interrupt the cleanup
    raise KeyboardInterrupt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--seconds", type=float, default=float("inf"))
    ap.add_argument("--params", default=DEFAULT_PARAMS_FILE, help="fitted models (run lead_lag_backtest first)")
    ap.add_argument("--refit", action="store_true", help="fit from --folder at startup instead of loading --params")
    ap.add_argument("--folder", default="exports")
    ap.add_argument("--pairs", nargs="*", default=None, help="e.g. NVDA:SNDK MU:CRWV (default: all fitted pairs)")
    ap.add_argument("--take-ticks", type=float, default=None, help="override the backtest's per-pair threshold")
    ap.add_argument("--take-size", type=int, default=Params.take_size)
    ap.add_argument("--no-quote", action="store_true")
    ap.add_argument("--half-spread", type=float, default=Params.half_spread_ticks)
    ap.add_argument("--quote-size", type=int, default=Params.quote_size)
    ap.add_argument("--max-pos", type=int, default=Params.max_pos)
    ap.add_argument("--quote-sizes", nargs="*", default=[], help="per-stock quote size, e.g. CRWV=8 SNDK=8")
    ap.add_argument("--skew", type=float, default=Params.skew_ticks_per_100, help="ticks of quote shift at +-100 position")
    ap.add_argument("--hedge", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="log signals, send no orders")
    ap.add_argument("--join", action="store_true", help="experimental floor/ceil quoting (lost money at size 20)")
    ap.add_argument("--quote-all", action="store_true",
                    help="also market-make every other stock (leaders, AMD, VRT) around its microprice")
    ap.add_argument("--rolling", action="store_true",
                    help="refit on the last --window-min minutes every --refit-min minutes; takes only when the "
                         "recent out-of-sample signal is strong")
    ap.add_argument("--window-min", type=float, default=20)
    ap.add_argument("--refit-min", type=float, default=3)
    ap.add_argument("--stat-arb", nargs="*", default=None,
                    help="add-on: spread mean-reversion on these pairs, e.g. NBIS:AVGO (run stat_arb backtest first)")
    ap.add_argument("--stat-arb-file", default="results/stat_arb_params.json")
    ap.add_argument("--stat-arb-size", type=int, default=5)
    ap.add_argument("--stat-arb-force", action="store_true", help="trade pairs even if the backtest disabled them")
    ap.add_argument("--flow-model", nargs="*", default=None,
                    help="followers to trade with the flow-only model from --flow-file instead of lead-lag, e.g. SNDK")
    ap.add_argument("--flow-file", default="results/flow_params.json")
    ap.add_argument("--flow-take-ticks", type=float, default=None, help="force IOC threshold for --flow-model followers")
    ap.add_argument("--pull-ticks", type=float, default=0.0,
                    help="cancel a follower quote when its leader moves >= this many ticks in 0.5s (0 = off)")
    ap.add_argument("--loop-sleep", type=float, default=Params.loop_sleep,
                    help="seconds between loops (0.1 default; 0.005 = react within ~5ms of a book change)")
    ap.add_argument("--rate", type=int, default=config.SAFE_RATE,
                    help=f"our request limit per second (default {config.SAFE_RATE}; exchange disconnects above "
                         f"{config.EXCHANGE_RATE_LIMIT}; 20 got us disconnected once, capped at 18)")
    ap.add_argument("--dislocation", default=None, help="add-on: trade pair-spread jumps back, e.g. SNDK:NVDA")
    ap.add_argument("--disl-dz", type=float, default=3.0)
    ap.add_argument("--disl-hold", type=float, default=30.0, help="seconds to hold before closing")
    ap.add_argument("--disl-size", type=int, default=5)
    ap.add_argument("--flatten-on-exit", action="store_true", help="IOC out of all positions on stop (max 5 ticks slippage)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if a.mock:
        from .mock import MockExchange
        links = {"SNDK": ("NVDA", 3, 0.8), "NBIS": ("AVGO", 1, 0.6), "CRWV": ("MU", 1, 0.6)}
        ex = SafeExchange(MockExchange(links=links, half_spread_ticks=0.5)); ex.e.connect()
        models, clock = _mock_models(ex), (lambda: float(ex.e.t))
    else:
        ex, clock = connect(), time.time
        if a.rate != config.SAFE_RATE:
            from .client import RateLimiter
            ex.limiter = RateLimiter(max(1, min(a.rate, 18)))
            log.info("rate limit %d req/s", ex.limiter.rate)
        if a.refit or not Path(a.params).exists():
            from .lead_lag_backtest import fit_from_folder
            log.info("fitting models from %s/books.csv", a.folder)
            models = fit_from_folder(a.folder)
            save_models(models, a.params)
        else:
            models = load_models(a.params)
    if a.pairs:
        want = {tuple(x.upper().split(":")) for x in a.pairs}
        models = [m for m in models if (m.leader, m.follower) in want]
    pinned = set()
    if a.flow_model:   # replace those followers' models with the flow-only model (one model per follower: no double trading)
        flow = {m.follower: m for m in load_models(a.flow_file)}
        for s in (x.upper() for x in a.flow_model):
            if s not in flow:
                raise SystemExit(f"{s} not in {a.flow_file}; run lead_lag_backtest --flow-only --out {a.flow_file}")
            fm = flow[s]
            if a.flow_take_ticks is not None:
                fm.take_ticks = a.flow_take_ticks
            models = [m for m in models if m.follower != s] + [fm]
            pinned.add(s)
    for m in models:
        log.info("model %s->%s a=%s b=%s flow=%s r2=%.3f take=%s", m.leader, m.follower,
                 [round(x, 3) for x in m.a], [round(x, 3) for x in m.b], [f"{x:.2e}" for x in m.c], m.r2, m.take_ticks)

    p = Params(take_ticks=a.take_ticks, take_size=a.take_size, quote=not a.no_quote, half_spread_ticks=a.half_spread,
               quote_size=a.quote_size, quote_sizes={k.upper(): int(v) for k, v in (x.split("=") for x in a.quote_sizes)}, max_pos=a.max_pos, skew_ticks_per_100=a.skew, join=a.join, pull_ticks=a.pull_ticks,
               loop_sleep=a.loop_sleep, record_every_s=0.2 if a.loop_sleep < 0.1 else 0.0, hedge=a.hedge, dry_run=a.dry_run,
               rolling=a.rolling, rolling_window_s=a.window_min * 60, refit_every_s=a.refit_min * 60)
    bot = LeadLag(ex, models, p, record=not a.mock, clock=clock, quote_only=config.STOCKS if a.quote_all else ())
    bot.pinned = pinned
    if a.rolling and not a.mock:
        try:   # start from the most recent window of recorded data instead of waiting 10+ min
            import pandas as pd
            from .explore import _read
            books = _read(Path(a.folder), "books.csv")
            if books is not None and not books.empty:
                recent = books[books.ts >= books.ts.max() - datetime.timedelta(seconds=p.rolling_window_s)]
                log.info("rolling: initial refit on last %.0f min of %s/books.csv", a.window_min, a.folder)
                bot.refit(recent)
        except Exception as e:
            log.warning("initial rolling refit failed: %s", e)
    signal.signal(signal.SIGTERM, _on_sigterm)   # `pkill -f optibook_bot` cancels our orders like Ctrl-C
    sa = None
    dl = None
    if a.dislocation:
        from .jumps import Dislocation
        da, db = a.dislocation.upper().split(":")
        dl = Dislocation(ex, da, db, dz=a.disl_dz, hold_s=a.disl_hold, size=a.disl_size, dry_run=a.dry_run)
        log.info("dislocation trader on %s/%s dz=%.1f hold=%.0fs size=%d", da, db, a.disl_dz, a.disl_hold, a.disl_size)
    if a.stat_arb:
        from .stat_arb import StatArb, load_specs
        want = {tuple(x.upper().split(":")) for x in a.stat_arb}
        specs = [s for s in load_specs(a.stat_arb_file) if (s["a"], s["b"]) in want and (s["enabled"] or a.stat_arb_force)]
        overlap = {x for s in specs for x in (s["a"], s["b"])} & set(bot.stocks)
        if overlap:
            raise SystemExit(f"--stat-arb stocks {sorted(overlap)} overlap the lead-lag pairs; pick other pairs or --pairs")
        if not specs:
            log.warning("stat-arb: no enabled pair among %s in %s (backtest disabled them) -> not trading", a.stat_arb, a.stat_arb_file)
        else:
            sa = StatArb(ex, specs, size=a.stat_arb_size, dry_run=a.dry_run)
            log.info("stat-arb on %s", [(s["a"], s["b"], s["window_s"], s["z_in"]) for s in specs])
    end, last_log = time.time() + a.seconds, 0.0
    try:
        while time.time() < end:
            if a.mock:
                ex.e.step()
            if not ex.ensure_connected():
                time.sleep(2)
                continue
            try:
                bot.step()
                for addon in (x for x in (dl,) if x):
                    books = {s: ex.book(s) for s in addon.stocks}
                    books = {s: b for s, b in books.items() if b is not None and b.bids and b.asks}
                    addon.step(clock(), books, {s: microprice(b) for s, b in books.items()})
                if sa:
                    books = {s: ex.book(s) for s in sa.stocks}
                    books = {s: b for s, b in books.items() if b is not None and b.bids and b.asks}
                    sa.step(clock(), books, {s: microprice(b) for s, b in books.items()})
            except Exception:   # one bad call must never kill the bot; log and keep going
                log.exception("step failed")
                bot.shutdown(); bot.resting.clear()   # cancel everything, requote from scratch next loop
                time.sleep(0.5)
            if time.time() - last_log > 5:
                last_log = time.time()
                try:
                    if bot.rec:
                        bot.rec.log_pnl(ex.e)
                    pos = ex.positions()
                    st = sorted(bot.step_ms) or [0.0]
                    age = sorted(bot.take_age_ms)
                    log.info("pnl=%s pos=%s signals=%d takes=%d pulls=%d blocked=%d errors=%d step_ms p50=%.1f max=%.1f "
                             "loops/s=%.0f%s", ex.pnl(), {s: pos.get(s, 0) for s in bot.stocks}, bot.signals, bot.takes,
                             bot.pulls, ex.rejected, ex.errors, st[len(st) // 2], st[-1], len(bot.step_ms) / 5,
                             f" take_book_age_ms p50={age[len(age) // 2]:.0f}" if age else "")
                    bot.step_ms.clear()
                except Exception as e:
                    log.warning("status log failed: %s", e)
            if not a.mock:
                time.sleep(p.loop_sleep)
    except KeyboardInterrupt:
        pass
    finally:
        bot.shutdown()
        if a.flatten_on_exit and not a.dry_run:
            for s in bot.stocks:
                ex.flatten(s)
        try:
            log.info("final pnl=%s pos=%s", ex.pnl(), ex.positions())
        except Exception:
            pass


if __name__ == "__main__":
    main()
