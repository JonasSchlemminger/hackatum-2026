# hackaTUM quant cheat sheet (27–29 Nov 2026, Garching)

**What to expect.** Challenges are revealed at the Friday opening ceremony (11 tracks, teams of 2–4).
Recent quant tracks:
- **Optiver 2023–2025** – algorithmic trading on their simulated exchange *Optibook* (Python).
  2025: "Dual Listing & News Feed Processing" – market-make, trade on simulated social-media headlines,
  arbitrage dual-listed stocks, live leaderboard. *PnL matters but is not the only judging factor.*
- **IMC 2025** – "IMCity: The Munich ETF Challenge" – trade on IMC's simulated exchange; markets driven by
  city signals (weather, air quality) – i.e. forecast an underlying and price an ETF/derivative on it.

## Concepts to have ready (in priority order)
1. **Order book basics** – bid/ask, mid, spread, microprice, limit vs IOC, position limits, tick size.
2. **Market making** – quote both sides around fair value; **inventory skew**; widen when volatile. Adverse selection.
3. **Arbitrage** – dual listings (same asset, two books), ETF vs basket (NAV = sum of weights × component prices), put-call parity.
4. **Signal → fair value** – news/sentiment (keyword rules first, LLM/transformer later), weather → demand regressions.
5. **Hedging** – after a fill, offset delta in the most liquid related instrument.
6. **Risk** – hard position caps, max-loss kill switch, cancel-all on errors/reconnect.
7. **Evaluation** – PnL, drawdown, Sharpe-ish, PnL attribution (spread capture vs. inventory vs. arb).

## Tools
Python 3.11+, numpy, pandas, matplotlib; the sponsor SDK; asyncio if the API is async; optional scikit-learn
or a small HF sentiment model for news. Log every book update + fill to CSV from minute one – that becomes your backtest data.

## 48-hour plan
| When | Do |
|---|---|
| Fri evening (first 3h) | Read rules + scoring, connect to exchange, print books, send one order, **log everything**. Push repo. |
| Fri night | v0: baseline market maker (`src/strategy/market_maker.py`) + risk guard live. Never be at zero orders. |
| Sat | v1: the challenge-specific edge (arb leg / news signal / ETF NAV). Backtest on logged data, tune on PnL **and** drawdown. |
| Sat night | Robustness: reconnects, exceptions, limits. Run unattended. |
| Sun morning | Freeze code ~3h before deadline. README results table, PnL plot, 3-slide pitch. |

## Pitch (judges look beyond PnL)
Problem → fair-value idea → risk management → results (plot + table) → what you'd do next. Show one thing you tried that failed and why.
