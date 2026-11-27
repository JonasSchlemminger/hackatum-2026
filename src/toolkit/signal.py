"""Signal processing for noisy time series (numpy only)."""
from __future__ import annotations
import numpy as np


def ewma(x, alpha: float) -> np.ndarray:
    out = np.empty(len(x)); out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def rolling_zscore(x, window: int) -> np.ndarray:
    x = np.asarray(x, float); z = np.full(len(x), np.nan)
    for i in range(window, len(x) + 1):
        w = x[i - window:i]; s = w.std()
        z[i - 1] = (x[i - 1] - w.mean()) / s if s > 0 else 0.0
    return z


def kalman_local_level(y, q: float, r: float, x0: float | None = None, p0: float = 1.0):
    """1-D Kalman filter for y_t = x_t + noise(r), x_t = x_{t-1} + noise(q).

    q/r is the knob: small => smooth, large => reactive. Returns (filtered means, variances).
    """
    y = np.asarray(y, float)
    x, p = (y[0] if x0 is None else x0), p0
    xs, ps = np.empty(len(y)), np.empty(len(y))
    for t, obs in enumerate(y):
        p = p + q                     # predict
        k = p / (p + r)               # gain
        x = x + k * (obs - x)         # update
        p = (1 - k) * p
        xs[t], ps[t] = x, p
    return xs, ps


def kalman(y, F, H, Q, R, x0, P0):
    """General linear Kalman filter. y: (T, m). Returns filtered states (T, n)."""
    x, P = np.asarray(x0, float), np.asarray(P0, float)
    out = []
    for obs in np.atleast_2d(y).reshape(len(y), -1):
        x = F @ x; P = F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ (obs - H @ x)
        P = (np.eye(len(x)) - K @ H) @ P
        out.append(x.copy())
    return np.array(out)


def dominant_frequencies(x, fs: float = 1.0, k: int = 3):
    """Top-k frequencies by FFT power (mean removed). Returns list of (freq, power)."""
    x = np.asarray(x, float) - np.mean(x)
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    idx = np.argsort(spec[1:])[::-1][:k] + 1
    return [(float(freqs[i]), float(spec[i])) for i in idx]


def fft_lowpass(x, cutoff: float, fs: float = 1.0) -> np.ndarray:
    """Zero out frequencies above cutoff. Non-causal: fine for analysis, NOT for live trading signals."""
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / fs)
    X[f > cutoff] = 0
    return np.fft.irfft(X, n=len(x))


def autocorr(x, max_lag: int) -> np.ndarray:
    x = np.asarray(x, float) - np.mean(x); d = (x * x).sum()
    return np.array([(x[:len(x) - l] * x[l:]).sum() / d for l in range(max_lag + 1)])


def cusum(x, threshold: float, drift: float = 0.0) -> list[int]:
    """Change-point detection: indices where cumulative deviation exceeds threshold (then resets)."""
    x = np.asarray(x, float); mu = x[0]
    gp = gn = 0.0; hits = []
    for i in range(1, len(x)):
        d = x[i] - mu
        gp, gn = max(0, gp + d - drift), min(0, gn + d + drift)
        if gp > threshold or gn < -threshold:
            hits.append(i); gp = gn = 0.0; mu = x[i]
    return hits
