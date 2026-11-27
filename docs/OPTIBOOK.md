# Optibook (Optiver, hackaTUM 2026) – how to run

Universe: AMD, AVGO, CRWV, MU, NBIS, NVDA, SNDK, VRT · tick 0.10 · position ±100 · outstanding volume 200 per stock ·
**25 req/s across everything (exceeding = disconnect)** · **one connection per team (a new one kicks the old one)**.

## Code (`src/optibook_bot/`)
| File | What it does |
|---|---|
| `client.py` | `connect()` → `SafeExchange` around `optibook.synchronous_client.Exchange` (falls back to `MockExchange` locally). All insert/amend/delete go through a sliding-window rate limiter (**15 req/s**, `config.SAFE_RATE`) and pre-trade checks: position + resting same-side volume + new ≤ 100, total resting ≤ 200. Also `flatten()` (IOC with capped slippage). |
| `recorder.py` | Logs book changes, public trade ticks, our fills, social-media posts (+ matched tickers) and PnL via `optibook.exporter.Exporter` → `exports/*.csv`. |
| `market_maker.py` | Quotes all 8 stocks around the microprice with inventory skew; only requotes a side when its price moved ≥ 1 tick; optional news skew. Records data while it runs. |
| `explore.py` | Reads `exports/` and prints: spreads & vol, return correlations, lead-lag, trade-flow → future return, news reactions at 1/5/30/120 s. |
| `news.py` | Rule-based sentiment + ticker matching (`config.ALIASES`). Extend after reading real posts. |
| `mock.py` | Offline exchange with the same method names, for tests and dry runs. |

## On the hackathon VS Code
```bash
git clone https://github.com/JonasSchlemminger/hackatum-2026.git && cd hackatum-2026
pip install -r requirements.txt            # pandas/numpy if missing; optibook is already installed
python -m pytest -q                        # sanity check (uses the mock)

# 1) Collect data first: passive, no orders (only if no bot is running – one connection!)
python -m src.optibook_bot.recorder --seconds 1800

# 2) Find the edge
python -m src.optibook_bot.explore --plot

# 3) Trade (records at the same time). Start small, watch the Visualiser.
python -m src.optibook_bot.market_maker --stocks NVDA AMD --size 5
python -m src.optibook_bot.market_maker --size 10 --half-spread 2 --news-ticks 3
```
Ctrl-C cancels all our orders (positions stay – flatten in the Visualiser or with `SafeExchange.flatten`).
Use `tmux` / `nohup … &` so the bot survives a closed browser tab.

## Where to look for edge (in this order)
1. **Spreads vs. volatility** (`explore` §1): stocks with wide, stable spreads and low vol → market make them first.
2. **News** (§5): if returns keep growing from 1 s to 30 s after a post, set `--news-ticks` (and consider IOC-taking in the post's direction right after it). Read `exports/feeds.csv` and extend `ALIASES` / word lists in `news.py`.
3. **Cross-stock structure** (§2, §3): highly correlated names → hedge inventory in a correlated stock instead of skewing; a robust lead-lag (|corr| > 0.1 on thousands of bars) → shift the follower's fair value by β × leader move.
4. **Trade flow / bots** (§4): if aggressor imbalance predicts returns, or one bot keeps trading at stale prices, lean against or with it.

## Rate budget
8 stocks × 2 sides × (delete + insert) = 32 requests for a full requote, i.e. > 2 s at 15 req/s. The bot only touches
sides whose price moved, but if you add strategies, keep a mental budget (`SafeExchange.limiter.available()`).
The limiter blocks rather than drops, so a slow loop is the symptom of too many requests.
