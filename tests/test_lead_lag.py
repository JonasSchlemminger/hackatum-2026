import warnings

import numpy as np
import pandas as pd
import pytest

from src.optibook_bot import config
from src.optibook_bot.client import RateLimiter, SafeExchange
from src.optibook_bot.explore import fwd_return
from src.optibook_bot.lead_lag import History, LeadLag, PairModel, Params, load_models, save_models
from src.optibook_bot.lead_lag_backtest import TAKES_OFF, run
from src.optibook_bot.mock import MockExchange

LINKS = {"SNDK": ("NVDA", 3, 0.8), "NBIS": ("AVGO", 1, 0.6), "CRWV": ("MU", 1, 0.6)}


class FakeClock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
    def sleep(self, d): self.t += d


def mock_books(n=2000, seed=1):
    e = MockExchange(seed=seed, links=LINKS, half_spread_ticks=0.5); e.connect()
    rows, t0 = [], pd.Timestamp("2026-11-28 10:00", tz="UTC")
    for i in range(n):
        e.step()
        for s in config.STOCKS:
            b = e.get_last_price_book(s)
            rows.append(dict(ts=t0 + pd.Timedelta(seconds=i), instrument=s, bid=b.bids[0].price,
                             bid_vol=b.bids[0].volume, ask=b.asks[0].price, ask_vol=b.asks[0].volume))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def models():
    return run(mock_books(), freq="1s", verbose=False)


def test_history_at():
    h = History()
    for t, p in [(0, 100), (1, 101), (2.5, 102)]:
        h.add(t, p)
    assert h.at(-1) is None
    assert h.at(1.9) == pytest.approx(np.log(101))
    assert h.at(10) == pytest.approx(np.log(102))


def test_fit_finds_the_lag(models):
    m = {x.follower: x for x in models}["SNDK"]
    # follower copies 0.8 x the leader move 3s later -> leader moves 1..3s ago all predict the next 5s
    assert all(c > 0.5 for c in m.a[:3]) and abs(m.a[4]) < 0.3
    assert m.r2 > 0.3
    assert m.take_ticks is not None and m.take_ticks != TAKES_OFF


def test_backtest_turns_off_takes_without_edge(models):
    # with 1 bar (=1s) delay a 1s lag is already gone -> no profitable threshold
    assert {x.follower: x for x in models}["NBIS"].take_ticks == TAKES_OFF


def test_params_roundtrip(models, tmp_path):
    p = tmp_path / "p.json"
    save_models(models, str(p))
    back = load_models(str(p))
    assert [(m.leader, m.follower, m.a) for m in back] == [(m.leader, m.follower, m.a) for m in models]


def _bot(models, **kw):
    e = MockExchange(seed=5, links=LINKS, half_spread_ticks=0.5); e.connect()
    c = FakeClock()
    ex = SafeExchange(e, limiter=RateLimiter(1000, clock=c, sleep=c.sleep))
    return LeadLag(ex, models, Params(**kw), record=False, clock=lambda: float(e.t)), ex


def test_strategy_trades_profitably_within_limits(models):
    sndk = [m for m in models if m.follower == "SNDK"]
    bot, ex = _bot(sndk, take_ticks=0.2)
    for _ in range(600):
        ex.e.step(); bot.step()
        assert all(abs(p) <= config.POSITION_LIMIT for p in ex.positions().values())
        for s in bot.stocks:
            orders = ex.outstanding(s).values()
            assert sum(o.volume for o in orders) <= config.OUTSTANDING_LIMIT
            assert sum(o.side == "bid" for o in orders) <= 1 and sum(o.side == "ask" for o in orders) <= 1
    assert bot.takes > 10
    assert ex.pnl() > 0
    bot.shutdown()
    assert all(not ex.outstanding(s) for s in bot.stocks)


def test_dry_run_sends_nothing(models):
    bot, ex = _bot(models, take_ticks=0.0, dry_run=True)
    for _ in range(200):
        ex.e.step(); bot.step()
    assert bot.signals > 0 and bot.takes == 0
    assert all(p == 0 for p in ex.positions().values())
    assert all(not ex.outstanding(s) for s in config.STOCKS)


def test_hedge_offsets_follower_in_leader():
    m = PairModel("MU", "CRWV", a=[0.0], b=[0.0], beta_now=1.0, take_ticks=TAKES_OFF)
    bot, ex = _bot([m], quote=False, hedge=True)
    ex.e.pos["CRWV"] = 40
    ex.e.step(); bot.step()
    want = -40 * ex.e.mid["CRWV"] / ex.e.mid["MU"]
    assert ex.positions()["MU"] < 0 and abs(ex.positions()["MU"]) <= 20      # first slice, capped at 20
    for _ in range(5):
        ex.e.step(); bot.step()
    assert abs(ex.positions()["MU"] - want) < 6


def test_fwd_return_no_warning():
    s = pd.Series([1.0, 2.0, 4.0, 8.0], index=pd.date_range("2026-01-01", periods=4, freq="1s", tz="UTC"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = fwd_return(s, 2)
    assert r.iloc[0] == pytest.approx(3.0) and np.isnan(r.iloc[-1])


def test_flow_history_buckets():
    from src.optibook_bot.lead_lag import FlowHistory, signed_volume
    from types import SimpleNamespace as NS
    f = FlowHistory()
    f.add(0.5, signed_volume([NS(volume=10, aggressor_side="bid"), NS(volume=3, aggressor_side="ask")]))
    f.add(1.5, -4)
    assert f.at(0) == 0 and f.at(1.0) == 7 and f.at(2.0) == 3
    m = PairModel("NVDA", "SNDK", a=[0.0], b=[0.0], c=[1e-5, 0.0])
    assert m.predict(lambda t: 0.0, lambda t: 0.0, 2.0, f.at) == pytest.approx(1e-5 * (3 - 7))


def test_backtest_picks_flow_variant_when_flow_predicts():
    rng = np.random.default_rng(0)
    n, t0 = 3000, pd.Timestamp("2026-11-28 10:00", tz="UTC")
    flow = rng.normal(0, 30, n).round()
    lead = 100 * np.exp(np.cumsum(rng.normal(0, 5e-4, n)))
    r_f = np.r_[0, 0, 2e-4 * flow[:-2]] + rng.normal(0, 5e-4, n)        # follower moves 2s after the flow
    foll = 70 * np.exp(np.cumsum(r_f))
    books, ticks = [], []
    for i in range(n):
        ts = t0 + pd.Timedelta(seconds=i)
        for s, p in (("NVDA", lead[i]), ("SNDK", foll[i])):
            books.append(dict(ts=ts, instrument=s, bid=p - 0.05, bid_vol=10, ask=p + 0.05, ask_vol=10))
        if flow[i]:
            ticks.append(dict(ts=ts + pd.Timedelta(milliseconds=500), instrument="SNDK", price=foll[i],
                              volume=abs(flow[i]), aggressor="bid" if flow[i] > 0 else "ask", buyer="", seller=""))
    m, = run(pd.DataFrame(books), pairs=[("NVDA", "SNDK")], freq="1s", ticks=pd.DataFrame(ticks), verbose=False)
    assert len(m.c) == 2 and m.c[0] > 0 and m.take_ticks != TAKES_OFF
    f, = run(pd.DataFrame(books), pairs=[("NVDA", "SNDK")], freq="1s", ticks=pd.DataFrame(ticks), verbose=False,
             flow_only=True)
    assert f.a == [] and f.b == [] and f.c[0] > 0 and f.take_ticks != TAKES_OFF
    assert f.predict(lambda t: None, lambda t: None, 10.0, lambda t: t) == pytest.approx(sum(f.c))   # no price history needed


def test_strategy_runs_with_flow_model(models):
    m = PairModel("NVDA", "SNDK", a=[0.5, 0.5, 0.5], b=[-0.2], c=[1e-5, 0.0], take_ticks=0.2)
    bot, ex = _bot([m])
    for _ in range(200):
        ex.e.step(); bot.step()
    assert bot.takes > 0
    assert not bot.flow["SNDK"].v                 # mock ticks are all our own fills -> excluded


def test_unstable_pair_gets_takes_off():
    # leader and follower independent -> out-of-sample r2 ~ 0 -> no takes even if a threshold looks lucky
    rng = np.random.default_rng(1)
    n, t0 = 2000, pd.Timestamp("2026-11-28 10:00", tz="UTC")
    rows = []
    for s, p0 in (("AVGO", 300), ("NBIS", 90)):
        px = p0 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
        rows += [dict(ts=t0 + pd.Timedelta(seconds=i), instrument=s, bid=px[i] - .05, bid_vol=10, ask=px[i] + .05,
                      ask_vol=10) for i in range(n)]
    m, = run(pd.DataFrame(rows), pairs=[("AVGO", "NBIS")], freq="1s", verbose=False, min_trades=1, min_hit=0.0)
    assert m.take_ticks == TAKES_OFF


def test_pairs_cli_accepts_space_separated(monkeypatch):
    import sys
    from src.optibook_bot import lead_lag
    seen = {}
    monkeypatch.setattr(sys, "argv", ["lead_lag", "--mock", "--seconds", "0", "--pairs", "NVDA:SNDK", "MU:CRWV"])
    monkeypatch.setattr(lead_lag, "LeadLag", lambda ex, models, *a, **k: seen.setdefault("m", models) and
                        type("B", (), {"stocks": [], "rec": None, "shutdown": lambda self: None, "resting": {}})())
    lead_lag.main()
    assert [(m.leader, m.follower) for m in seen["m"]] == [("NVDA", "SNDK"), ("MU", "CRWV")]


def test_diag_runs(tmp_path, monkeypatch, capsys):
    import sys
    from src.optibook_bot import lead_lag_diag
    books = mock_books(n=1900)
    books.to_csv(tmp_path / "books.csv", index=False)
    t = books.ts.iloc[-1000]
    pd.DataFrame([dict(ts=t, instrument="SNDK", side="bid", price=70.0, volume=5, order_id=1),
                  dict(ts=t, instrument="CRWV", side="ask", price=999.0, volume=5, order_id=2)]).to_csv(
        tmp_path / "fills.csv", index=False)
    pd.DataFrame({"ts": books.ts.iloc[::400], "pnl": range(len(books.ts.iloc[::400]))}).to_csv(tmp_path / "pnl.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["diag", "--folder", str(tmp_path), "--window", "10min"])
    lead_lag_diag.main()
    out = capsys.readouterr().out
    assert "NVDA->SNDK" in out and "OUR FILLS" in out and "PnL change" in out


def test_rolling_refit_turns_takes_on_and_off():
    import time as _t
    start = [PairModel("NVDA", "SNDK", a=[0.0] * 5, b=[0.0] * 3, take_ticks=TAKES_OFF),
             PairModel("AVGO", "NBIS", a=[0.0] * 5, b=[0.0] * 3, take_ticks=TAKES_OFF)]
    bot, ex = _bot(start, rolling=True, rolling_window_s=600, refit_every_s=60, take_size=5)
    for _ in range(700):
        ex.e.step(); bot.step()
    on = {m.follower: m for m in bot.models}
    assert on["SNDK"].take_ticks < TAKES_OFF and on["SNDK"].r2_test > 0.2      # lag 3s -> tradeable
    assert bot.takes > 0
    t0 = _t.time(); bot.last_refit = -1e9; bot._maybe_refit(float(ex.e.t)); assert _t.time() - t0 < 3   # refit is cheap
    ex.e.links = {}                                    # regime change: the lag disappears
    for _ in range(700):
        ex.e.step(); bot.step()
    assert all(m.take_ticks == TAKES_OFF for m in bot.models)
    assert all(abs(p) <= config.POSITION_LIMIT for p in ex.positions().values())


def test_quote_all_joins_best_on_every_stock():
    m = PairModel("NVDA", "SNDK", a=[0.0], b=[0.0], take_ticks=TAKES_OFF)
    e = MockExchange(seed=5, half_spread_ticks=0.5); e.connect()
    c = FakeClock()
    ex = SafeExchange(e, limiter=RateLimiter(1000, clock=c, sleep=c.sleep))
    bot = LeadLag(ex, [m], Params(quote_size=20), record=False, clock=lambda: float(e.t), quote_only=config.STOCKS)
    e.step(); bot.step()
    for s in config.STOCKS:
        bid, ask = ex.best(s)
        prices = {o.side: o.price for o in ex.outstanding(s).values()}
        assert prices.get("bid", 0) <= bid + 1e-9 and prices.get("ask", 1e9) >= ask - 1e-9   # never cross
        assert "bid" in prices and "ask" in prices
    for _ in range(300):
        e.step(); bot.step()
        assert all(abs(p) <= config.POSITION_LIMIT for p in ex.positions().values())


def test_stat_arb_backtest_and_live():
    from src.optibook_bot import stat_arb
    from src.optibook_bot.stat_arb import StatArb, run as sa_run
    # cointegrated pair: A = B + mean-reverting noise (AR(1)), wide moves vs the 1-tick spread
    rng = np.random.default_rng(2)
    n, t0 = 3600, pd.Timestamp("2026-11-28 10:00", tz="UTC")
    lb = np.log(100) + np.cumsum(rng.normal(0, 3e-4, n))
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.97 * e[i - 1] + rng.normal(0, 1.5e-3)
    la = lb + e
    rows = []
    for s, l in (("CRWV", la), ("MU", lb)):
        px = np.exp(l)
        rows += [dict(ts=t0 + pd.Timedelta(seconds=i), instrument=s, bid=round(px[i] - .05, 2), bid_vol=50,
                      ask=round(px[i] + .05, 2), ask_vol=50) for i in range(n)]
    spec, = sa_run(pd.DataFrame(rows), pairs=[("CRWV", "MU")], verbose=False)
    assert spec["enabled"] and spec["net"] > 0
    # costs matter: a pure random-walk pair must not be enabled
    rows2 = [dict(r) for r in rows]
    rw = np.exp(np.log(100) + np.cumsum(rng.normal(0, 3e-4, n)))
    for r in rows2:
        if r["instrument"] == "CRWV":
            i = int((r["ts"] - t0).total_seconds()); r["bid"], r["ask"] = rw[i] - .05, rw[i] + .05
    spec2, = sa_run(pd.DataFrame(rows2), pairs=[("CRWV", "MU")], verbose=False)
    assert not spec2["enabled"]
    # live add-on trades toward targets and respects limits
    ex = SafeExchange(MockExchange(seed=1), limiter=RateLimiter(1000, clock=FakeClock(), sleep=lambda d: None)); ex.e.connect()
    sa = StatArb(ex, [dict(spec, window_s=60)], size=5)
    from src.optibook_bot.market_maker import microprice
    for t in range(600):
        ex.e.step()
        books = {s: ex.book(s) for s in sa.stocks}
        sa.step(float(t), books, {s: microprice(b) for s, b in books.items()})
        assert all(abs(p) <= config.POSITION_LIMIT for p in ex.positions().values())
    assert sa.trades > 0


def test_stat_arb_passive_backtest_runs():
    from src.optibook_bot.stat_arb import run as sa_run
    books = mock_books(n=1500)
    out = sa_run(books, pairs=[("CRWV", "MU")], verbose=False, passive=True)
    assert out and out[0]["enabled"] is False          # passive never enables live trading by itself


def test_own_trades_do_not_count_as_flow():
    m = PairModel("NVDA", "SNDK", a=[0.5, 0.5, 0.5], b=[-0.2], c=[1e-5, 0.0], take_ticks=0.2)
    bot, ex = _bot([m])
    for _ in range(200):
        ex.e.step(); bot.step()
    assert bot.takes > 0
    assert not bot.flow["SNDK"].v        # in the mock every public tick is ours -> nothing counted


def test_flow_model_replaces_lead_lag_for_that_follower(tmp_path, monkeypatch):
    import sys
    from src.optibook_bot import lead_lag
    ll = [PairModel("NVDA", "SNDK", a=[0.1], b=[0.0], take_ticks=0.5), PairModel("MU", "CRWV", a=[0.1], b=[0.0], take_ticks=0.5)]
    fl = [PairModel("NVDA", "SNDK", c=[6e-6, 7e-6], take_ticks=TAKES_OFF)]
    save_models(ll, str(tmp_path / "ll.json")); save_models(fl, str(tmp_path / "fl.json"))
    seen = {}

    class Fake:
        stocks, rec, resting = [], None, {}
        def __init__(self, ex, models, *a, **k): seen["models"] = models
        def shutdown(self): pass
    monkeypatch.setattr(lead_lag, "connect", lambda: SafeExchange(MockExchange()))
    monkeypatch.setattr(lead_lag, "LeadLag", Fake)
    monkeypatch.setattr(sys, "argv", ["ll", "--seconds", "0", "--params", str(tmp_path / "ll.json"),
                                      "--flow-model", "SNDK", "--flow-file", str(tmp_path / "fl.json"), "--flow-take-ticks", "0.5"])
    lead_lag.main()
    by = {m.follower: m for m in seen["models"]}
    assert len(seen["models"]) == 2 and by["SNDK"].c and not by["SNDK"].a and by["SNDK"].take_ticks == 0.5


def test_rolling_refit_skips_pinned_follower():
    fm = PairModel("NVDA", "SNDK", c=[1e-5, 0.0], take_ticks=0.5)
    bot, ex = _bot([fm, PairModel("AVGO", "NBIS", a=[0.0] * 5, b=[0.0] * 3, take_ticks=TAKES_OFF)],
                   rolling=True, rolling_window_s=300, refit_every_s=60)
    bot.pinned = {"SNDK"}
    for _ in range(400):
        ex.e.step(); bot.step()
    by = {m.follower: m for m in bot.models}
    assert by["SNDK"] is fm and by["NBIS"].r2_test is not None


def test_pull_follower_ask_when_leader_jumps_up():
    m = PairModel("NVDA", "SNDK", a=[0.0], b=[0.0], take_ticks=TAKES_OFF)
    bot, ex = _bot([m], pull_ticks=2, quote_size=5)
    sides = lambda: {o.side for o in ex.outstanding("SNDK").values()}
    for _ in range(50):                          # (the mock fills resting quotes randomly; wait for both sides)
        ex.e.step(); bot.step()
        if ex.e.t >= 5 and sides() == {"bid", "ask"}:
            break
    bot.pulls = 0
    assert sides() == {"bid", "ask"}
    ex.e.mid["NVDA"] += 0.5                      # leader jumps 5 ticks
    ex.e.t += 0.2; bot.step()
    assert sides() == {"bid"} and bot.pulls == 1  # stale ask pulled before it gets sniped
    ex.e.t += 2; bot.step()                      # back after the cooldown (no new leader move)
    assert sides() == {"bid", "ask"}


def test_pull_off_by_default():
    m = PairModel("NVDA", "SNDK", a=[0.0], b=[0.0], take_ticks=TAKES_OFF)
    bot, ex = _bot([m], quote_size=5)
    for _ in range(5):
        ex.e.step(); bot.step()
    ex.e.mid["NVDA"] += 0.5
    ex.e.t += 0.2; bot.step()
    assert bot.pulls == 0


def test_fast_loop_stores_history_only_on_book_change():
    m = PairModel("NVDA", "SNDK", a=[0.5], b=[0.0], take_ticks=TAKES_OFF)
    bot, ex = _bot([m], record_every_s=1.0)
    ex.e.step(); bot.step()
    n = len(bot.hist["NVDA"].t)
    for _ in range(50):                  # 50 loops, market unchanged
        ex.e.t += 0.01; bot.step()
    assert len(bot.hist["NVDA"].t) == n and len(bot.step_ms) == 51
    ex.e.step(); bot.step()
    assert len(bot.hist["NVDA"].t) == n + 1


def test_jumps_detects_reverting_jumps(tmp_path, monkeypatch, capsys):
    from src.optibook_bot import jumps
    rng = np.random.default_rng(3)
    n, t0 = 2400, pd.Timestamp("2026-11-28 10:00", tz="UTC")
    p = 200 + np.cumsum(rng.normal(0, 0.02, n))
    for k in range(100, n - 100, 120):               # +3.0 jump that fully reverts over 10 s
        p[k:k + 10] += 3.0 * (1 - np.arange(10) / 10)
    rows = [dict(ts=t0 + pd.Timedelta(seconds=i), instrument="AVGO", bid=round(p[i] - .05, 1), bid_vol=10,
                 ask=round(p[i] - .05, 1) + .1, ask_vol=10) for i in range(n)]
    books = pd.DataFrame(rows)
    df = jumps.single_stock(jumps.make_grid(books, "250ms"), 0.25, [10])
    s = jumps.summarize_single(df)
    assert s.loc[(10, 15), "events"] >= 10 and s.loc[(10, 15), "fade"] > 10 and s.loc[(10, 15), "cont"] < -10
    books.to_csv(tmp_path / "books.csv", index=False)
    import sys
    monkeypatch.setattr(sys, "argv", ["jumps", "--folder", str(tmp_path)])
    jumps.main()
    assert "SINGLE-STOCK JUMPS" in capsys.readouterr().out


def test_dislocation_enters_on_z_jump_and_exits_after_hold():
    from src.optibook_bot.jumps import Dislocation
    from src.optibook_bot.market_maker import microprice
    e = MockExchange(seed=4); e.connect()
    ex = SafeExchange(e, limiter=RateLimiter(1000, clock=FakeClock(), sleep=lambda d: None))
    d = Dislocation(ex, "SNDK", "NVDA", window=60, dz=3, z_min=3, hold_s=10, size=5)
    def tick(t):
        books = {s: ex.book(s) for s in d.stocks}
        d.step(float(t), books, {s: microprice(b) for s, b in books.items()})
    for t in range(80):
        e.step(); tick(t)
    assert d.open is None
    e.mid["SNDK"] *= 1.03                         # SNDK gaps up 3% vs NVDA -> z jumps -> short SNDK, long NVDA
    tick(80)
    assert d.open and d.open["qa"] < 0                      # NVDA hedge size depends on the mock's beta
    assert ex.positions()["SNDK"] == -5 and ex.positions()["NVDA"] == d.open["qb"]
    for t in range(81, 95):
        tick(t)
    assert d.open is None and ex.positions()["SNDK"] == 0 and ex.positions()["NVDA"] == 0


def test_take_size_zero_disables_all_lead_lag_and_flow_takes(models):
    flow = PairModel("NVDA", "SNDK", c=[1e-3, 0.0], take_ticks=0.0)
    bot, ex = _bot(models + [flow], take_ticks=0.0, take_size=0)
    for _ in range(300):
        ex.e.step(); bot.step()
    assert bot.takes == 0 and bot.signals == 0 and ex.errors == 0


def test_per_stock_quote_sizes():
    m = PairModel("NVDA", "SNDK", a=[0.0], b=[0.0], take_ticks=TAKES_OFF)
    bot, ex = _bot([m], quote_size=5, quote_sizes={"SNDK": 8})
    ex.e.step(); bot.step()
    assert {o.volume for o in ex.outstanding("SNDK").values()} == {8}
