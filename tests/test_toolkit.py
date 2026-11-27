import numpy as np

from src.toolkit import decision as dm, markov as mk, signal as sp


def test_stationary_two_state():
    P = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert np.allclose(mk.stationary(P), [5 / 6, 1 / 6])


def test_expected_flips_until_two_heads():
    # states: 0 = no progress, 1 = one H, 2 = HH (absorbing). Known answer: 6.
    P = np.array([[0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0, 1]])
    _, _, t = mk.absorbing(P, [2])
    assert np.isclose(t[0], 6)


def test_gamblers_ruin():
    # fair game, start at 1 of 0..3 -> P(reach 3) = 1/3
    P = np.zeros((4, 4)); P[0, 0] = P[3, 3] = 1
    for i in (1, 2):
        P[i, i - 1] = P[i, i + 1] = 0.5
    tr, B, _ = mk.absorbing(P, [0, 3])
    assert np.isclose(B[tr.index(1), 1], 1 / 3)


def test_estimate_transitions_and_viterbi():
    P = np.array([[0.95, 0.05], [0.1, 0.9]])
    seq = mk.simulate(P, 0, 20_000, seed=1)
    assert np.allclose(mk.estimate_transitions(seq, 2), P, atol=0.02)
    B = np.array([[0.9, 0.1], [0.2, 0.8]])
    obs = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0])
    assert mk.viterbi(obs, np.array([0.5, 0.5]), P, B).tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0]


def test_backward_induction_matches():
    # same game, encoded generically: state = current face, t=0 decide reroll
    faces = list(range(1, 7))
    V, pol = dm.backward_induction(
        1, faces, lambda t, s: ["keep", "reroll"],
        lambda t, s, a: [(1, s, 0)] if a == "keep" else [(1 / 6, f, 0) for f in faces],
        terminal_value=lambda s: s)
    assert np.isclose(np.mean([V[0][f] for f in faces]), 4.25)
    assert pol[0][3] == "reroll" and pol[0][4] == "keep"


def test_value_iteration_simple():
    # 2 states, action 1 moves to rewarding state 1
    P = np.array([[[1, 0], [0, 1]], [[0, 1], [0, 1]]], dtype=float)
    R = np.array([[0, 0], [1, 1]], dtype=float)
    V, pol = dm.value_iteration(P, R, gamma=0.9)
    assert pol[0] == 1 and np.isclose(V[1], 10)


def test_secretary_kelly_bandit():
    assert dm.secretary_threshold(100) == 37
    assert np.isclose(dm.kelly_fraction(0.6, 1), 0.2)
    rng = np.random.default_rng(0); probs = [0.2, 0.5, 0.8]
    ts = dm.ThompsonBernoulli(3, seed=0)
    for _ in range(2000):
        a = ts.select(); ts.update(a, int(rng.random() < probs[a]))
    assert ts.a.argmax() == 2


def test_signal_tools():
    rng = np.random.default_rng(0)
    t = np.arange(1000)
    x = np.sin(2 * np.pi * 0.05 * t) + 0.3 * rng.normal(size=1000)
    assert abs(sp.dominant_frequencies(x)[0][0] - 0.05) < 1e-3
    level = np.r_[np.zeros(500), np.ones(500) * 3]
    y = level + rng.normal(0, 1, 1000)
    xs, _ = sp.kalman_local_level(y, q=0.01, r=1.0)
    assert np.abs(xs[-100:] - 3).mean() < np.abs(y[-100:] - 3).mean()
    hits = sp.cusum(y, threshold=15)
    assert any(480 <= h <= 560 for h in hits)
    ac = sp.autocorr(np.sin(2 * np.pi * t / 20), 20)
    assert ac[20] > 0.9 and ac[10] < -0.9
