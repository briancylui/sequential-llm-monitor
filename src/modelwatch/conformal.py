"""Conformal e-detectors for closed models, monitored with canary prompts.

A verifier sends canary prompts k = 1..K repeatedly and scores each response
with a fixed black-box score (for example a proxy model's log-likelihood).
Before a change, the responses to one canary are i.i.d., so within each canary
the smoothed conformal p-values are i.i.d. uniform. A betting function turns
them into e-factors, and the Shiryaev-Roberts and CUSUM recursions of
``detectors`` turn those into e-detectors.

Which canary to send next is a bandit problem. Validity holds when the policy
depends on past p-values only (see ``Monitor``); a policy that peeks at raw
scores can break it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

KAPPA = 0.3


def smoothed_p_value(past: np.ndarray, new: float, u: float) -> float:
  """Conformal p-value of ``new`` against ``past``; large scores give small p.

  Args:
    past: Earlier scores from the same canary.
    new: The new score.
    u: A Uniform(0, 1) draw used to break ties.

  Returns:
    (#{past > new} + u * (#{past == new} + 1)) / (len(past) + 1).
  """
  greater = np.count_nonzero(past > new)
  ties = np.count_nonzero(past == new) + 1
  return (greater + u * ties) / (len(past) + 1)


def two_sided_bet(p: np.ndarray | float, kappa: float = KAPPA) -> np.ndarray:
  """Power betting function averaged over both tails; integrates to 1."""
  p = np.clip(p, 1e-12, 1.0 - 1e-12)
  return 0.5 * kappa * (p ** (kappa - 1.0) + (1.0 - p) ** (kappa - 1.0))


class Monitor:
  """Runs one canary-monitoring episode with a given arm-selection policy.

  Policies:
    ``round_robin``: cycles through canaries.
    ``fixed``: always the canary ``fixed_arm``.
    ``ucb``: UCB on each canary's mean log e-factor since the last CUSUM
      reset. It uses p-values only, so validity is preserved.
    ``peek``: picks the canary whose next score is most likely to fall outside
      the range of its past scores, judged with an archive of older scores. It
      uses raw scores and is shown only as an invalid counterexample.
  """

  def __init__(self, policy: str, n_arms: int, fixed_arm: int = 0,
               archives: Sequence[np.ndarray] | None = None,
               ucb_scale: float = 1.0, warm_start: bool = False):
    self.policy = policy
    self.n_arms = n_arms
    self.fixed_arm = fixed_arm
    self.archives = ([np.sort(a) for a in archives]
                     if archives is not None else None)
    self.ucb_scale = ucb_scale
    # With warm_start, the archive joins each canary's bag as earlier
    # observations that are never bet on. Under no change the archive and the
    # stream are i.i.d. together, so later p-values stay i.i.d. uniform.
    self.scores = ([list(a) for a in archives] if warm_start
                   else [[] for _ in range(n_arms)])
    self.n_warm = ([len(a) for a in archives] if warm_start
                   else [0] * n_arms)
    self.sum_log_e = np.zeros(n_arms)
    self.count = np.zeros(n_arms)
    self.t = 0
    self.since_reset = 0
    self.log_sr = -np.inf
    self.log_cusum = 0.0

  def _choose(self) -> int:
    if self.policy == "round_robin":
      return self.t % self.n_arms
    if self.policy == "fixed":
      return self.fixed_arm
    if self.policy == "ucb":
      unseen = np.flatnonzero(self.count == 0)
      if unseen.size:
        return int(unseen[0])
      mean = self.sum_log_e / self.count
      bonus = self.ucb_scale * np.sqrt(
          2.0 * np.log(self.since_reset + 1.0) / self.count)
      return int(np.argmax(mean + bonus))
    if self.policy == "peek":
      chance = np.empty(self.n_arms)
      for k in range(self.n_arms):
        past = self.scores[k][self.n_warm[k]:]
        if not past:
          chance[k] = 1.0
          continue
        arch = self.archives[k]
        below = np.searchsorted(arch, min(past)) / len(arch)
        above = 1.0 - np.searchsorted(arch, max(past), "right") / len(arch)
        chance[k] = below + above
      return int(np.argmax(chance))
    raise ValueError(f"unknown policy {self.policy}")

  def step(self, draw_score) -> tuple[int, float]:
    """Chooses a canary, observes its score, and updates the detectors.

    Args:
      draw_score: Callable mapping a canary index to its next score.

    Returns:
      The canary pulled and the log e-factor.
    """
    arm = self._choose()
    score = draw_score(arm)
    past = np.asarray(self.scores[arm])
    p = smoothed_p_value(past, score, np.random.random())
    log_e = float(np.log(two_sided_bet(p)))
    self.scores[arm].append(score)
    self.log_sr = log_e + np.logaddexp(self.log_sr, 0.0)
    self.log_cusum = log_e + max(self.log_cusum, 0.0)
    self.t += 1
    self.since_reset += 1
    self.sum_log_e[arm] += log_e
    self.count[arm] += 1
    if self.policy == "ucb" and self.log_cusum <= 0.0:
      self.sum_log_e[:] = 0.0
      self.count[:] = 0.0
      self.since_reset = 0
    return arm, log_e


def run_episode(monitor: Monitor, pre: Sequence[np.ndarray],
                post: Sequence[np.ndarray], nu: int,
                horizon: int) -> dict[str, np.ndarray]:
  """Runs a monitor on pooled scores, switching sources after ``nu`` queries.

  Each canary's pre-change and post-change pools are consumed in order, so the
  caller should shuffle them. A canary whose pool is exhausted ends the
  episode early; the remaining entries of the output are NaN.

  Returns:
    Dict with ``log_sr``, ``log_cusum`` and ``arm`` arrays of length horizon.
  """
  used_pre = np.zeros(monitor.n_arms, dtype=int)
  used_post = np.zeros(monitor.n_arms, dtype=int)
  out = {k: np.full(horizon, np.nan) for k in ("log_sr", "log_cusum", "arm")}
  for t in range(horizon):
    changed = t >= nu

    def draw(arm: int, changed: bool = changed) -> float:
      pool, used = (post, used_post) if changed else (pre, used_pre)
      if used[arm] >= len(pool[arm]):
        raise IndexError
      used[arm] += 1
      return float(pool[arm][used[arm] - 1])

    try:
      arm, _ = monitor.step(draw)
    except IndexError:
      break
    out["log_sr"][t] = monitor.log_sr
    out["log_cusum"][t] = monitor.log_cusum
    out["arm"][t] = arm
  return out
