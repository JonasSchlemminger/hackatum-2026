"""Markov chain toolkit: the 80% you need for puzzle-style and modelling challenges."""
from __future__ import annotations
import numpy as np


def stationary(P: np.ndarray) -> np.ndarray:
    """Stationary distribution pi with pi P = pi (solves the linear system, robust for small chains)."""
    n = P.shape[0]
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1); b[-1] = 1
    return np.linalg.lstsq(A, b, rcond=None)[0]


def n_step(P: np.ndarray, start: np.ndarray, n: int) -> np.ndarray:
    """Distribution after n steps from a start distribution."""
    return start @ np.linalg.matrix_power(P, n)


def absorbing(P: np.ndarray, absorbing_states: list[int]):
    """Absorbing chain analysis.

    Returns (transient_idx, B, t): B[i, j] = P(absorbed in absorbing_states[j] | start transient i),
    t[i] = expected steps until absorption. Classic for "expected number of flips until HTH" etc.
    """
    n = P.shape[0]
    tr = [i for i in range(n) if i not in absorbing_states]
    Q = P[np.ix_(tr, tr)]
    R = P[np.ix_(tr, absorbing_states)]
    N = np.linalg.inv(np.eye(len(tr)) - Q)  # fundamental matrix
    return tr, N @ R, N @ np.ones(len(tr))


def estimate_transitions(seq, n_states: int, alpha: float = 0.0) -> np.ndarray:
    """MLE transition matrix from an observed integer state sequence (alpha = Laplace smoothing)."""
    C = np.full((n_states, n_states), alpha, dtype=float)
    for a, b in zip(seq[:-1], seq[1:]):
        C[a, b] += 1
    rows = C.sum(1, keepdims=True)
    rows[rows == 0] = 1
    return C / rows


def simulate(P: np.ndarray, start: int, steps: int, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = [start]
    for _ in range(steps):
        out.append(rng.choice(len(P), p=P[out[-1]]))
    return np.array(out)


def viterbi(obs, pi: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Most likely hidden-state path of an HMM (log-space). B[state, observation]."""
    eps = 1e-300
    lp, lA, lB = np.log(pi + eps), np.log(A + eps), np.log(B + eps)
    T, S = len(obs), len(pi)
    delta = np.zeros((T, S)); back = np.zeros((T, S), dtype=int)
    delta[0] = lp + lB[:, obs[0]]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + lA
        back[t] = scores.argmax(0)
        delta[t] = scores.max(0) + lB[:, obs[t]]
    path = [int(delta[-1].argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return np.array(path[::-1])


def forward_filter(obs, pi: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """P(hidden state at t | observations up to t) – online regime probabilities."""
    alpha = pi * B[:, obs[0]]; alpha /= alpha.sum()
    out = [alpha]
    for o in obs[1:]:
        alpha = (alpha @ A) * B[:, o]; alpha /= alpha.sum()
        out.append(alpha)
    return np.array(out)
