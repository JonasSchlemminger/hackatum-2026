# General quant prep: Markov chains, decisions, signal processing

Built for non-trading quant challenges (the kind Jane Street or QuantCo might set).
**Heads up:** neither firm shows up in hackaTUM's public archives (2023–2025 quant tracks were Optiver and IMC),
so this is prep for the *style* of challenge each firm is known for, not a past task.

- **Jane Street** – probability puzzles, expected value, games and betting, optimal strategy; clean reasoning matters more than heavy ML.
- **QuantCo** – applied data science for insurance and retail: pricing, demand and risk models (GLMs, gradient boosting),
  causal effects, uncertainty, and well-engineered Python (they maintain open-source tools like `glum`).

Toolkit: `src/toolkit/` (numpy only, tested in `tests/test_toolkit.py`).

## 1. Markov chains (`markov.py`)
| Question you'll get | Tool |
|---|---|
| Long-run share of time in each state | `stationary(P)` (solve πP = π, Σπ = 1) |
| "Expected steps until…", "probability of reaching X before Y" | `absorbing(P, absorbing_states)` → fundamental matrix N = (I−Q)⁻¹; t = N·1, B = N·R |
| Pattern waiting times (HH, HTH…) | build states = longest matched prefix, then `absorbing` |
| Fit a chain from data | `estimate_transitions(seq, n, alpha)` |
| Hidden regimes (bull/bear, machine OK/broken) | HMM: `forward_filter` (online probs), `viterbi` (best path) |

Know by heart: gambler's ruin P(win) = i/N (fair) and (1−(q/p)^i)/(1−(q/p)^N); E[flips to HH] = 6, HTH = 10, HHH = 14.

## 2. Decision making (`decision.py`)
- **Expected value + linearity** first; condition on the first step (same idea as the Markov recursion).
- **Finite games** ("roll again or stop", "how many rounds"): `backward_induction` – solve from the last step back.
- **Infinite / discounted** problems: `value_iteration` for an MDP (states, actions, P, R, γ).
- **Optimal stopping**: secretary rule (skip n/e, then take the first best-so-far), `secretary_threshold(n)`. Generally: stop when the immediate payoff ≥ continuation value.
- **Explore/exploit**: `UCB1`, `ThompsonBernoulli`. Report regret curves.
- **Betting / sizing**: `kelly_fraction(p, b)`; bet half-Kelly in practice.
- **Always** verify a closed form with `monte_carlo(fn)` – a 10-line simulation catches most errors.

## 3. Signal processing (`signal.py`)
| Goal | Tool | Note |
|---|---|---|
| Smooth noisy series online | `ewma`, `kalman_local_level(y, q, r)` | q/r ratio = reactivity |
| Track position + velocity, fuse sensors | `kalman(y, F, H, Q, R, x0, P0)` | constant-velocity: F=[[1,dt],[0,1]], H=[[1,0]] |
| Find periodicity | `dominant_frequencies`, `autocorr` | remove mean/trend first |
| Denoise offline | `fft_lowpass` | non-causal → never use for live signals (look-ahead!) |
| Detect regime change | `cusum`, HMM `forward_filter` | |
| Outliers / mean reversion | `rolling_zscore` | |

Pitfalls judges look for: look-ahead bias, train/test leakage on time series (use walk-forward splits), not reporting uncertainty.

## 4. Applied DS checklist (QuantCo-style)
1. Baseline first (mean, GLM / logistic regression), then gradient boosting (LightGBM).
2. Right loss for the target: Poisson/Tweedie for counts and claims, log-loss for probabilities; check calibration.
3. Time-aware or grouped cross-validation; no leakage.
4. Explain: feature effects (partial dependence/SHAP), confidence intervals, business impact in € terms.
5. Clean repo: typed functions, tests, reproducible `requirements.txt`. That is judged too.

## 5. Practice (1–2 hours)
- Five Jane Street-style warm-ups: E[rolls until a 6]=6; E[rolls until two 6s in a row]=42; the reroll-once dice game (=4.25, in tests); the secretary problem for n=10; Kelly at p=0.55, even odds (=0.10).
- Run a Kalman filter on noisy data from `np.cumsum(rng.normal(size=500))` + noise and plot it against the EWMA.
- Fit a 2-state HMM regime model to any price series' sign of returns.
