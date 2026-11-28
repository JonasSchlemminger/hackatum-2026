# Optibook (Optiver, hackaTUM 2026) – how to run

Universe: AMD, AVGO, CRWV, MU, NBIS, NVDA, SNDK, VRT · tick 0.10 · position ±100 · outstanding volume 200 per stock ·
**25 req/s across everything (exceeding = disconnect)** · **one connection per team (a new one kicks the old one)**.

## Code (`src/optibook_bot/`)
| File | What it does |
|---|---|
| `client.py` | `connect()` → `SafeExchange` around `optibook.synchronous_client.Exchange` (falls back to `MockExchange` locally). All insert/amend/delete go through a sliding-window rate limiter (**15 req/s**, `config.SAFE_RATE`) and pre-trade checks: position + resting same-side volume + new ≤ 100, total resting ≤ 200. Also `flatten()` (IOC with capped slippage). |
| `recorder.py` | Logs book changes, public trade ticks, our fills, social-media posts (+ matched tickers) and PnL via `optibook.exporter.Exporter` → `exports/*.csv`. |
| `market_maker.py` | Quotes all 8 stocks around the microprice with inventory skew; only requotes a side when its price moved ≥ 1 tick; optional news skew. Records data while it runs. |
| `lead_lag.py` | Lead-lag bot on NVDA→SNDK, AVGO→NBIS, MU→CRWV: follower fair = microprice × exp(predicted next-5s return from the leader's and its own last 1 s returns); IOC-takes the follower when the stale book is beyond fair by `take_ticks`, quotes around fair, optional leader hedge. Records data while it runs. |
| `lead_lag_backtest.py` | Fits the models (OLS) on `exports/books.csv`, backtests IOC takes out of sample (markouts after paying the spread), picks `take_ticks` per pair → `results/lead_lag_params.json`. |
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

## Lead-lag bot – run it (browser terminal, one line at a time)
Paste each line separately; `nohup … &` keeps the bot alive if the tab drops. Use `tail -n`, not `tail -f`.
```bash
cd /home/workspace/hackatum-2026
git pull
pkill -f optibook_bot                       # one connection per team: stop recorder / market maker first (cancels their orders)
python -m src.optibook_bot.lead_lag_backtest   # fit + pick thresholds from exports/, prints a table per pair
nohup python -m src.optibook_bot.lead_lag --dry-run > ll.log 2>&1 &
tail -n 30 ll.log                           # TAKE lines = what it would have done; no orders sent
pkill -f optibook_bot
nohup python -m src.optibook_bot.lead_lag --take-size 5 --quote-size 5 > ll.log 2>&1 &
grep -E "pnl=|TAKE" ll.log | tail -n 20
```
Reading the backtest table: `markNs` = average ticks earned per share N seconds after the fill (spread already paid);
`take_ticks = 99` means no profitable threshold, so that pair only quotes. Refit after more data with the same command
(the bot keeps recording into `exports/`), then restart the bot. Useful flags: `--pairs NVDA:SNDK`, `--take-ticks 0.5`,
`--no-quote`, `--hedge` (offset follower inventory in the leader), `--max-pos 50`, `--flatten-on-exit`, `--refit`.
**The lag regime switches** (see `python -m src.optibook_bot.lead_lag_diag`: per-15-min lag correlations, our fill
markouts, PnL per window). So run with `--rolling`: the bot refits every 3 min on the last 20 min of its own book data
(first 2/3 train, last 1/3 test) and turns IOC takes on for a pair only when the test part has r2 > 0.02, >= 8 trades
and >= 50 % winners; otherwise it just quotes. Logs a `REFIT` line per pair (main lag, test r2, takes on/off).
`nohup python -m src.optibook_bot.lead_lag --rolling --pairs NVDA:SNDK MU:CRWV --take-size 5 --quote-size 5 --max-pos 40 > ll.log 2>&1 &`
`--quote-all` also market-makes every other stock around its microprice (passive markouts were positive on all names).
**Warning:** `--quote-all --quote-size 20` with `--join --half-spread 0.5` flipped hourly PnL from +45 to -40 within
minutes (picked off). Defaults are back to the original quoting (half-spread 1, nearest tick); scale up one change at a time. Watch `python -m src.optibook_bot.lead_lag_diag` section 2 (passive markouts per stock)
and drop names that go negative.
**Stat arb (pairs mean reversion)**: `python -m src.optibook_bot.stat_arb` backtests CRWV/MU, NBIS/AVGO, SNDK/NVDA on
exports/ (rolling hedge ratio + z-score of the log spread, IOC at the opposite best, i.e. paying the 1-tick spread on
both legs, 1 s latency) over windows 300/900/1800 s and z_in 1.5-3; a pair is enabled only if net positive in both
halves of the data. Run it inside the lead-lag bot on stocks the lead-lag pairs don't use:
`nohup python -m src.optibook_bot.lead_lag --rolling --pairs NVDA:SNDK MU:CRWV --take-size 5 --quote-size 5 --max-pos 40 --stat-arb NBIS:AVGO > ll.log 2>&1 &`
`pkill -f optibook_bot` now cancels all our orders like Ctrl-C; positions stay unless `--flatten-on-exit` was given.

## Where to look for edge (in this order)
1. **Spreads vs. volatility** (`explore` §1): stocks with wide, stable spreads and low vol → market make them first.
2. **News** (§5): if returns keep growing from 1 s to 30 s after a post, set `--news-ticks` (and consider IOC-taking in the post's direction right after it). Read `exports/feeds.csv` and extend `ALIASES` / word lists in `news.py`.
3. **Cross-stock structure** (§2, §3): highly correlated names → hedge inventory in a correlated stock instead of skewing; a robust lead-lag (|corr| > 0.1 on thousands of bars) → shift the follower's fair value by β × leader move.
4. **Trade flow / bots** (§4): if aggressor imbalance predicts returns, or one bot keeps trading at stale prices, lean against or with it.

## Rate budget
8 stocks × 2 sides × (delete + insert) = 32 requests for a full requote, i.e. > 2 s at 15 req/s. The bot only touches
sides whose price moved, but if you add strategies, keep a mental budget (`SafeExchange.limiter.available()`).
The limiter blocks rather than drops, so a slow loop is the symptom of too many requests.
