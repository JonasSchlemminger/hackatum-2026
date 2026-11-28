from src.optibook_bot import config
from src.optibook_bot.client import RateLimiter, SafeExchange
from src.optibook_bot.market_maker import MarketMaker, Params
from src.optibook_bot.mock import MockExchange
from src.optibook_bot.news import signals
from src.optibook_bot.recorder import LocalExporter, Recorder, tickers_in


class FakeClock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
    def sleep(self, d): self.t += d


def test_rate_limiter_never_exceeds_window():
    c = FakeClock(); rl = RateLimiter(15, clock=c, sleep=c.sleep)
    stamps = []
    for _ in range(100):
        rl.acquire(); stamps.append(c.t)
    for i, t in enumerate(stamps):
        assert sum(1 for u in stamps if t <= u < t + 1.0) <= 15
    assert stamps[-1] >= 6  # 100 requests at 15/s take > 6s


def _safe():
    e = MockExchange(); e.connect()
    c = FakeClock()
    return SafeExchange(e, limiter=RateLimiter(1000, clock=c, sleep=c.sleep))


def test_position_limit_counts_resting_orders():
    ex = _safe()
    ex.e.pos["AMD"] = 75
    assert ex.insert("AMD", "bid", 1.0, 50) is None          # 75 + 50 > 100 (example from the rules)
    assert ex.insert("AMD", "bid", 1.0, 20) is not None
    assert ex.insert("AMD", "bid", 1.0, 10) is None          # 75 + 20 resting + 10 > 100
    assert ex.insert("AMD", "ask", 9999, 100) is not None    # selling is fine


def test_outstanding_volume_limit():
    ex = _safe()
    assert ex.insert("NVDA", "bid", 1.0, 100) is not None
    assert ex.insert("NVDA", "ask", 9999, 100) is not None
    assert ex.insert("NVDA", "ask", 9999, 1) is None         # 201 > 200


def test_market_maker_runs_and_respects_limits(tmp_path):
    ex = _safe()
    mm = MarketMaker(ex, Params(size=10), record=False)
    for _ in range(300):
        ex.e.step(); mm.step()
        assert all(abs(p) <= config.POSITION_LIMIT for p in ex.positions().values())
        for s in config.STOCKS:
            assert sum(o.volume for o in ex.outstanding(s).values()) <= config.OUTSTANDING_LIMIT
            bids = [o for o in ex.outstanding(s).values() if o.side == "bid"]
            asks = [o for o in ex.outstanding(s).values() if o.side == "ask"]
            assert len(bids) <= 1 and len(asks) <= 1
    mm.shutdown()
    assert all(not ex.outstanding(s) for s in config.STOCKS)


def test_recorder_and_explore(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    e = MockExchange(seed=3); e.connect()
    rec = Recorder(e, exporter=LocalExporter("exports"), folder="exports")
    for _ in range(400):
        e.step(); rec.snapshot(e)
    assert (tmp_path / "exports" / "books.csv").exists()
    import sys
    from src.optibook_bot import explore
    monkeypatch.setattr(sys, "argv", ["explore", "--folder", "exports", "--freq", "1ms"])
    explore.main()
    out = capsys.readouterr().out
    assert "RETURN CORRELATION" in out and "LEAD-LAG" in out


def test_news_mapping():
    assert tickers_in("Nvidia and CoreWeave sign a deal") == ["CRWV", "NVDA"]
    assert signals("Micron beats estimates, raises guidance")["MU"] > 0
    assert signals("Broadcom misses, guidance cut")["AVGO"] < 0


def test_take_through_own_quote_cancels_it_instead_of_self_trading():
    ex = _safe()
    bid, ask = ex.best("NVDA")
    q = ex.insert("NVDA", "ask", ask, 5)                    # our resting ask at the best ask
    assert q is not None
    assert ex.insert("NVDA", "bid", ask, 5, "ioc") is not None   # would self-trade -> our ask is pulled first
    assert q not in ex.outstanding("NVDA")
    assert ex.errors == 0


def test_order_exceptions_never_raise_and_shutdown_survives_disconnect():
    ex = _safe()
    ex.e.insert_order = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    assert ex.insert("AMD", "bid", 1.0, 1) is None and ex.errors == 1
    ex.e.disconnect()
    ex.e.connect = lambda: None                              # reconnect fails
    ex.shutdown(config.STOCKS)                               # must not raise


def test_ensure_connected_reconnects():
    ex = _safe()
    ex.e.disconnect()
    assert ex.ensure_connected() and ex.e.is_connected()


def test_rate_limiter_spaces_requests():
    c = FakeClock(); rl = RateLimiter(15, clock=c, sleep=c.sleep)
    stamps = []
    for _ in range(10):
        rl.acquire(); stamps.append(c.t)
    assert min(b - a for a, b in zip(stamps, stamps[1:])) >= 0.5 / 15 - 1e-9
