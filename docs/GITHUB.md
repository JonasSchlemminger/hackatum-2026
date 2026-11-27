# Uploading to GitHub

## What to commit / not commit
| Commit | Never commit |
|---|---|
| `src/`, `backtest/`, `tests/` | `.env`, API keys, exchange passwords |
| `README.md` with approach + results table | raw data, recorded logs, `*.parquet`, `*.pkl` |
| `requirements.txt`, `.gitignore`, `LICENSE` | `.venv/`, `__pycache__/`, notebook checkpoints |
| small result plots (`results/*.png`), pitch PDF (`docs/`) | sponsor SDK/data if their rules forbid it |
| notebooks **with outputs cleared** | anything > ~50 MB (GitHub blocks > 100 MB) |

## First push (one teammate)
```bash
cd hackatum-quant-starter
git init -b main
git add .
git status            # check: no .env, no data files listed
git commit -m "Initial hackaTUM quant starter"

# Option A – GitHub CLI (creates repo + pushes)
gh auth login
gh repo create <team>-hackatum-2026 --private --source=. --push

# Option B – web: create an empty repo on github.com (no README), then
git remote add origin https://github.com/<you>/<team>-hackatum-2026.git
git push -u origin main
```
Add teammates: repo → Settings → Collaborators (or `gh repo edit` / web).
Keep it **private** during the event; switch to public at submission if the challenge requires it
(`gh repo edit --visibility public --accept-visibility-change-consequences`).

## During the event (everyone)
```bash
git clone https://github.com/<you>/<team>-hackatum-2026.git
git switch -c feat/arb-leg          # one branch per idea
git add -p && git commit -m "Add dual-listing arb"
git pull --rebase origin main && git push -u origin feat/arb-leg
gh pr create --fill                 # or merge directly if you're moving fast
```
Commit small and often – the history shows judges how you iterated.

## Before submission
```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
git ls-files | grep -Ei '\.env|key|secret|\.csv|\.parquet'   # should print nothing sensitive
git tag v1.0-submission && git push --tags
```
Put the repo link in the submission form (Devpost or whatever the organisers announce).

**Leaked a key?** Rotate it immediately; deleting the commit is not enough.
