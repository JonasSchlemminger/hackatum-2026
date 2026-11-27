# <Team name> – <Challenge name> @ hackaTUM 2026

> One sentence: what our bot does and the headline result (e.g. "Market-making + dual-listing arb bot, +X PnL on the final leaderboard, max drawdown Y").

## Team
| Name | Role | GitHub |
|---|---|---|
| ... | Strategy / quant | @... |
| ... | Infra / exchange client | @... |
| ... | Data / analysis / pitch | @... |

## Challenge
Short summary of the task in our own words (sponsor, exchange/simulator, instruments, scoring).

## Approach
1. **Signal / fair value** – how we estimate the "true" price (mid, microprice, cross-listing, news sentiment, ETF NAV...).
2. **Quoting / execution** – spread, size, inventory skew, when we take vs. make.
3. **Risk** – position limits, hedging, kill switch, max loss.
4. **What we tried that didn't work** – judges like this.

## Results
| Version | Idea | PnL | Sharpe-ish | Max DD | Trades |
|---|---|---|---|---|---|
| v0 | baseline symmetric quotes | | | | |
| v1 | + inventory skew | | | | |
| v2 | + arb / news signal | | | | |

Plots live in `results/` (PnL curve, position over time).

## Optibook quick start
See [docs/OPTIBOOK.md](docs/OPTIBOOK.md): `python -m src.optibook_bot.recorder`, `... .explore`, `... .market_maker`.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in exchange credentials (never commit .env)
python -m src.main --dry-run   # paper mode
python -m backtest.run_backtest
pytest -q
```

## Repo layout
```
src/optibook_bot/  Optiver Optibook bot: safe client, recorder, market maker, explore (docs/OPTIBOOK.md)
src/            generic template: exchange client, strategy, risk
backtest/       offline simulator + replay of recorded data
notebooks/      exploration (cleared outputs before commit)
data/           local only, git-ignored (README explains how to get it)
results/        small plots/CSVs we want judges to see
docs/           slides / pitch PDF
src/toolkit/    general quant: markov.py, decision.py, signal.py (see docs/GENERAL_QUANT.md)
tests/          quick sanity tests for strategy, risk + toolkit
```

## License
MIT – see `LICENSE`. Check the sponsor's rules: do not publish their SDK/data if they forbid it.
