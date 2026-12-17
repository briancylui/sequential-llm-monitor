"""E-detectors on arrays of log e-factors.

Convention: ``log_e`` has shape (n_streams, n_tokens); entry (i, t) is log E_t for
stream i, where E_t is a predictable e-factor: E_P[E_t | F_{t-1}] <= 1.  Nothing here
assumes i.i.d. data.  The only input is the sequence of conditional e-factors.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def sr_path(log_e: np.ndarray) -> np.ndarray:
    """Shiryaev-Roberts e-detector: M_t = E_t (M_{t-1} + 1), M_0 = 0. Returns log M_t."""
    n, T = log_e.shape
    out = np.empty((n, T), dtype=np.float64)
    prev = np.full(n, -np.inf)
    for t in range(T):
        prev = log_e[:, t] + np.logaddexp(prev, 0.0)
        out[:, t] = prev
    return out


def cusum_path(log_e: np.ndarray) -> np.ndarray:
    """CUSUM e-detector: W_t = E_t max(W_{t-1}, 1), W_0 = 1. Returns log W_t."""
    n, T = log_e.shape
    out = np.empty((n, T), dtype=np.float64)
    prev = np.zeros(n)
    for t in range(T):
        prev = log_e[:, t] + np.maximum(prev, 0.0)
        out[:, t] = prev
    return out


def mixture_sr_path(log_e_grid: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted mixture of SR detectors over a grid of bets.

    ``log_e_grid`` has shape (n_grid, n_streams, n_tokens).  Each arm runs its own
    recursion, so the update is O(n_grid) per token, not O(t).  A convex combination of
    e-detectors is an e-detector.
    """
    k = log_e_grid.shape[0]
    w = np.full(k, 1.0 / k) if weights is None else np.asarray(weights, float)
    paths = np.stack([sr_path(log_e_grid[j]) for j in range(k)])
    return logsumexp(paths, axis=0, b=w.reshape(-1, 1, 1))


def first_crossing(log_stat: np.ndarray, threshold: float) -> np.ndarray:
    """1-indexed first time log_stat >= log(threshold); np.inf when never crossed."""
    hit = log_stat >= np.log(threshold)
    any_hit = hit.any(axis=1)
    first = hit.argmax(axis=1).astype(float) + 1.0
    first[~any_hit] = np.inf
    return first


def bounded_mix(log_e: np.ndarray, lam: float = 1.0, b: float = np.inf, delta: float = 0.0
                ) -> np.ndarray:
    """Tolerant factor: (1 - lam + lam * min(L, b)) / (1 + lam * b * delta).

    Valid (conditional mean <= 1) for any served law r_t with TV(r_t, p_t) <= delta.
    With delta=0 and b=inf, lam=1, this is the plain factor.  delta>0 needs finite b.
    """
    if delta > 0 and not np.isfinite(b):
        raise ValueError("delta > 0 requires finite clip level b")
    L = np.exp(np.minimum(log_e, 700.0))
    if np.isfinite(b):
        L = np.minimum(L, b)
    val = 1.0 - lam + lam * L
    disc = 1.0 + (lam * b * delta if delta > 0 else 0.0)
    with np.errstate(divide="ignore"):
        return np.log(val) - np.log(disc)


def thin(log_e: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Audit only a Bernoulli(rate) fraction of tokens; skipped tokens get factor 1."""
    keep = rng.random(log_e.shape) < rate
    return np.where(keep, log_e, 0.0)


def censored_mean(times: np.ndarray, horizon: float) -> float:
    """Restricted mean E[min(T, horizon)]; a lower bound on the ARL when censored."""
    return float(np.minimum(times, horizon).mean())


def kaplan_meier_rate(times: np.ndarray, horizon: int) -> float:
    """Exponential-rate ARL estimate: (total exposure) / (#events). inf if no event."""
    events = np.isfinite(times) & (times <= horizon)
    exposure = np.minimum(times, horizon).sum()
    return float(exposure / events.sum()) if events.sum() else float("inf")


def gaussian_cusum_path(z: np.ndarray, drift: float = 0.25) -> np.ndarray:
    """Classical two-sided CUSUM on standardized residuals (baseline, not anytime-valid)."""
    n, T = z.shape
    up, dn = np.zeros(n), np.zeros(n)
    out = np.empty((n, T))
    for t in range(T):
        up = np.maximum(up + z[:, t] - drift, 0.0)
        dn = np.maximum(dn - z[:, t] - drift, 0.0)
        out[:, t] = np.maximum(up, dn)
    return out


def block_z_alarm(y: np.ndarray, var: np.ndarray, block: int, z_crit: float) -> np.ndarray:
    """Batch audit: repeated fixed-n z tests on disjoint blocks; alarm time per stream."""
    n, T = y.shape
    m = T // block
    if m == 0:
        return np.full(n, np.inf)
    s = y[:, : m * block].reshape(n, m, block).sum(axis=2)
    v = var[:, : m * block].reshape(n, m, block).sum(axis=2)
    z = np.abs(s) / np.sqrt(np.maximum(v, 1e-12))
    hit = z >= z_crit
    out = (hit.argmax(axis=1) + 1.0) * block
    out[~hit.any(axis=1)] = np.inf
    return out
