"""Diluted substitution: e-factors, information, and the converse bound.

A provider that serves Q only some of the time induces the served law
r = (1 - eps) p + eps q. If each token is chosen independently (a blend), the
per-token information KL(r || p) is about eps^2 chi^2(q || p) / 2. If each
request is routed as a whole, the information per request is roughly linear
in eps. ``converse_power`` bounds the detection probability of every
detector by the cumulative information.
"""

from __future__ import annotations

import numpy as np


def blend_log_factor(log_ratio: np.ndarray, lam: float) -> np.ndarray:
  """log(1 - lam + lam * exp(log_ratio)), computed stably."""
  if lam >= 1.0:
    return log_ratio
  return np.logaddexp(np.log1p(-lam), np.log(lam) + log_ratio)


def turn_log_ratios(log_ratio: np.ndarray, turn: np.ndarray) -> list:
  """Sums per-token log-ratios within each turn of each stream.

  Args:
    log_ratio: Array (n_streams, n_tokens) of log q_t(X_t) - log p_t(X_t).
    turn: Array of the same shape giving each token's turn index.

  Returns:
    List over streams of (turn_end_positions, per-turn log-ratio sums). Only
    turns that end before the last token are kept.
  """
  out = []
  for lr, tn in zip(log_ratio, turn):
    ends = np.flatnonzero(np.diff(tn) != 0)
    sums = np.add.reduceat(lr, np.r_[0, ends + 1])[:len(ends)]
    out.append((ends, sums))
  return out


def converse_power(info: np.ndarray | float, alpha: np.ndarray | float
                   ) -> np.ndarray:
  """Upper bound on P(alarm by H) for any detector with P_inf(alarm) <= alpha.

  From kl(pi, alpha) <= I_H and kl(pi, alpha) >= pi log(1 / alpha) - log 2.
  """
  return np.minimum(1.0, (np.asarray(info) + np.log(2.0))
                    / np.log(1.0 / np.asarray(alpha)))


def undetectable_budget(eps_grid: np.ndarray, info_per_unit: np.ndarray,
                        horizon_units: np.ndarray, alpha: float,
                        beta: float, tokens_per_unit: float = 1.0
                        ) -> np.ndarray:
  """Largest number of substituted tokens with detection probability <= beta.

  Uses the converse: detection probability is at most beta whenever
  horizon * I(eps) <= beta * log(1 / alpha) - log 2. I(eps) is interpolated
  log-linearly on ``eps_grid``.

  Args:
    eps_grid: Increasing substitution rates.
    info_per_unit: Information per unit (token or request) at each rate.
    horizon_units: Horizons, in units.
    alpha: False-alarm probability allowed by the horizon.
    beta: Largest detection probability the cheater accepts.
    tokens_per_unit: Tokens per unit, to report the budget in tokens.

  Returns:
    Array of substituted-token budgets, one per horizon.
  """
  slack = beta * np.log(1.0 / alpha) - np.log(2.0)
  fine = np.logspace(np.log10(eps_grid[0]), np.log10(eps_grid[-1]), 400)
  info = np.exp(np.interp(np.log(fine), np.log(eps_grid),
                          np.log(info_per_unit)))
  out = []
  for h in np.atleast_1d(horizon_units):
    ok = fine[h * info <= slack]
    out.append(ok.max() * h * tokens_per_unit if ok.size else 0.0)
  return np.asarray(out)
