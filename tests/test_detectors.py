"""Checks on an order-1 Markov source, where conditional laws are known exactly."""
import numpy as np

from modelwatch import detectors as d


def markov_streams(P, n, T, rng):
    k = P.shape[0]
    x = np.zeros((n, T), dtype=int)
    prev = start = rng.integers(0, k, size=n)
    cdf = P.cumsum(axis=1)
    for t in range(T):
        u = rng.random(n)
        x[:, t] = (u[:, None] > cdf[prev]).sum(axis=1)
        prev = x[:, t]
    return x, start[:, None]


def conditional_log_lr(x, P, Q, start):
    prev = np.concatenate([start, x[:, :-1]], axis=1)
    return np.log(Q[prev, x]) - np.log(P[prev, x])


P = np.array([[0.85, 0.10, 0.05], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]])
Q = np.array([[0.60, 0.25, 0.15], [0.25, 0.55, 0.20], [0.15, 0.25, 0.60]])


def _run(mat, n=4000, T=4000, seed=0):
    rng = np.random.default_rng(seed)
    x, start = markov_streams(mat, n, T, rng)
    return conditional_log_lr(x, P, Q, start)


def test_sr_recursion_matches_definition():
    rng = np.random.default_rng(1)
    le = rng.normal(size=(1, 30))
    brute = [np.log(sum(np.exp(le[0, j:t + 1].sum()) for j in range(t + 1))) for t in range(30)]
    assert np.allclose(d.sr_path(le)[0], brute)


def test_cusum_is_dominated_by_sr():
    le = _run(P, n=20, T=500)
    assert (d.cusum_path(le) <= d.sr_path(le) + 1e-9).all()


def test_factor_mean_one_under_dependent_null():
    le = _run(P, n=4000, T=400)
    assert abs(np.exp(le).mean() - 1.0) < 0.02


def test_sr_minus_t_is_a_martingale():
    # E[M_t] = t under the null: the defining identity behind ARL >= c.  M_t is a sum of
    # likelihood-ratio products, so its sample mean is heavy-tailed and biased low at large
    # t; a short horizon keeps the Monte Carlo honest (at t=60 with n=2e5 the s.e. is ~87).
    le = _run(P, n=200000, T=12, seed=3)
    m = np.exp(d.sr_path(le)).mean(axis=0)
    assert np.all(np.abs(m - np.arange(1, 13)) / np.arange(1, 13) < 0.03)


def test_arl_lower_bound_and_finite_horizon_bound():
    le = _run(P)
    sr = d.sr_path(le)
    for c in (20, 100, 500):
        t = d.first_crossing(sr, c)
        assert d.censored_mean(t, le.shape[1]) >= 0.9 * min(c, le.shape[1] * 0.6)
        for m in (10, 100, 1000):
            assert (t <= m).mean() <= m / c + 0.02


def test_detects_under_alternative():
    le = _run(Q, n=500, T=2000)
    t = d.first_crossing(d.sr_path(le), 1000)
    assert np.isfinite(t).all()


def test_mixture_grid_matches_single_arm():
    le = _run(P, n=5, T=100)
    assert np.allclose(d.mixture_sr_path(le[None]), d.sr_path(le))


def test_tolerant_factor_valid_within_tv_ball():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(20), size=2000)
    q = rng.dirichlet(np.ones(20), size=2000)
    delta, b, lam = 0.02, 8.0, 0.7
    L = q / p
    fac = (1 - lam + lam * np.minimum(L, b)) / (1 + lam * b * delta)
    # adversarial r: move delta mass from smallest-factor to largest-factor outcomes
    worst = []
    for i in range(p.shape[0]):
        order = np.argsort(fac[i])
        r = p[i].copy()
        left = delta
        for j in order:
            take = min(left, r[j])
            r[j] -= take
            left -= take
            if left <= 0:
                break
        r[order[-1]] += delta - left
        worst.append((r * fac[i]).sum())
    assert max(worst) <= 1.0 + 1e-9


def test_thinning_keeps_null_validity():
    le = _run(P, n=4000, T=800)
    th = d.thin(le, 0.25, np.random.default_rng(0))
    t = d.first_crossing(d.sr_path(th), 100)
    assert (t <= 50).mean() <= 0.5 + 0.02
