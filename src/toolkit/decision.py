"""Decision making under uncertainty: MDPs, bandits, optimal stopping, betting."""
from __future__ import annotations
import math
import numpy as np


def value_iteration(P: np.ndarray, R: np.ndarray, gamma: float = 0.95, tol: float = 1e-9):
    """Solve an MDP. P[a, s, s'] transition probs, R[s, a] expected reward.

    Returns (V, policy). For finite-horizon games use backward induction instead (see `backward_induction`).
    """
    A, S, _ = P.shape
    V = np.zeros(S)
    while True:
        Qsa = R + gamma * np.einsum("ast,t->sa", P, V)
        V_new = Qsa.max(1)
        if np.abs(V_new - V).max() < tol:
            return V_new, Qsa.argmax(1)
        V = V_new


def backward_induction(horizon: int, states, actions, step, terminal_value):
    """Finite-horizon DP. step(t, s, a) -> list of (prob, next_state, reward).

    Returns V[t][s] and policy[t][s]. Use for dice games, "roll again or stop", inventory puzzles.
    """
    V = [dict() for _ in range(horizon + 1)]
    pol = [dict() for _ in range(horizon)]
    for s in states:
        V[horizon][s] = terminal_value(s)
    for t in range(horizon - 1, -1, -1):
        for s in states:
            best, best_a = -math.inf, None
            for a in actions(t, s):
                q = sum(p * (r + V[t + 1][s2]) for p, s2, r in step(t, s, a))
                if q > best:
                    best, best_a = q, a
            V[t][s], pol[t][s] = best, best_a
    return V, pol


def secretary_threshold(n: int) -> int:
    """Optimal number of candidates to skip in the secretary problem (~ n/e)."""
    best_r, best_p = 1, 0.0
    for r in range(1, n + 1):
        p = (r - 1) / n * sum(1 / (i - 1) for i in range(r, n + 1)) if r > 1 else 1 / n
        if p > best_p:
            best_r, best_p = r, p
    return best_r - 1


def kelly_fraction(p: float, b: float) -> float:
    """Kelly bet size for win prob p and net odds b (win b per 1 staked). Negative => don't bet."""
    return p - (1 - p) / b


class UCB1:
    """Multi-armed bandit, deterministic and easy to explain to judges."""

    def __init__(self, n_arms: int):
        self.n = np.zeros(n_arms); self.mean = np.zeros(n_arms); self.t = 0

    def select(self) -> int:
        self.t += 1
        untried = np.where(self.n == 0)[0]
        if len(untried):
            return int(untried[0])
        return int(np.argmax(self.mean + np.sqrt(2 * np.log(self.t) / self.n)))

    def update(self, arm: int, reward: float) -> None:
        self.n[arm] += 1
        self.mean[arm] += (reward - self.mean[arm]) / self.n[arm]


class ThompsonBernoulli:
    """Bayesian bandit for 0/1 rewards (Beta posteriors). Usually beats UCB in practice."""

    def __init__(self, n_arms: int, seed: int | None = None):
        self.a = np.ones(n_arms); self.b = np.ones(n_arms)
        self.rng = np.random.default_rng(seed)

    def select(self) -> int:
        return int(np.argmax(self.rng.beta(self.a, self.b)))

    def update(self, arm: int, reward: int) -> None:
        self.a[arm] += reward; self.b[arm] += 1 - reward


def monte_carlo(fn, n: int = 100_000, seed: int | None = 0):
    """Estimate E[fn(rng)] with a 95% CI. Use it to sanity-check every closed-form answer."""
    rng = np.random.default_rng(seed)
    x = np.array([fn(rng) for _ in range(n)], dtype=float)
    se = x.std(ddof=1) / math.sqrt(n)
    return x.mean(), (x.mean() - 1.96 * se, x.mean() + 1.96 * se)
