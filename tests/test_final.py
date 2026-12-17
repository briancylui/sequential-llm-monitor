"""Tests for the conformal canary monitor and the dilution helpers."""

import numpy as np
import pytest
from scipy import integrate

from modelwatch import conformal
from modelwatch import dilution


def test_two_sided_bet_integrates_to_one():
  """The betting function is a density on [0, 1]."""
  value, _ = integrate.quad(conformal.two_sided_bet, 0.0, 1.0, limit=200)
  assert value == pytest.approx(1.0, abs=1e-3)


def test_conformal_p_values_are_uniform_under_iid():
  """Smoothed p-values of an i.i.d. stream look uniform."""
  rng = np.random.default_rng(0)
  scores = rng.standard_normal(4000)
  ps = [conformal.smoothed_p_value(scores[:i], scores[i], rng.random())
        for i in range(len(scores))]
  hist, _ = np.histogram(ps, bins=10, range=(0, 1))
  assert hist.min() > 330 and hist.max() < 470


def test_ucb_keeps_mean_e_factor_at_one_under_null():
  """UCB on p-values keeps E[f(U)] = 1 under the null."""
  rng = np.random.default_rng(1)
  np.random.seed(1)
  monitor = conformal.Monitor("ucb", 6)
  pools = [rng.standard_normal(20000) for _ in range(6)]
  used = np.zeros(6, dtype=int)

  def draw(arm):
    used[arm] += 1
    return pools[arm][used[arm] - 1]

  es = [np.exp(monitor.step(draw)[1]) for _ in range(20000)]
  assert np.mean(es) == pytest.approx(1.0, abs=0.05)


def test_blend_factor_has_mean_one_under_p():
  """1 - lam + lam q/p has mean one under p."""
  rng = np.random.default_rng(2)
  p = rng.dirichlet(np.ones(50))
  q = rng.dirichlet(np.ones(50))
  log_ratio = np.log(q) - np.log(p)
  for lam in (0.1, 0.5, 1.0):
    mean = np.sum(p * np.exp(dilution.blend_log_factor(log_ratio, lam)))
    assert mean == pytest.approx(1.0, abs=1e-9)


def test_turn_log_ratios_sums_within_turns():
  """Per-turn sums keep only completed turns."""
  lr = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
  turn = np.array([[1, 1, 2, 2, 3]])
  ends, sums = dilution.turn_log_ratios(lr, turn)[0]
  assert ends.tolist() == [1, 3]
  assert sums.tolist() == [3.0, 7.0]


def test_converse_power_is_capped():
  """The converse bound is capped at one."""
  assert dilution.converse_power(100.0, 0.01) == 1.0
  assert dilution.converse_power(0.0, 0.01) == pytest.approx(
      np.log(2) / np.log(100))
