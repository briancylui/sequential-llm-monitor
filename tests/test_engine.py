"""Exact checks of the engine's e-factors with a fake model: conditional means under p."""
import numpy as np
import torch

from modelwatch import engine as E
from modelwatch.models import CondModel, entropy_terms


class Fake(CondModel):
    """Markov-1 categorical law over a small vocabulary."""

    def __init__(self, seed, vocab=30):
        g = torch.Generator().manual_seed(seed)
        self.table = torch.log_softmax(torch.randn(vocab, vocab, generator=g) * 2.0, dim=1)
        self.vocab, self.name = vocab, f"fake{seed}"

    def log_probs(self, histories, temperature=1.0):
        last = torch.tensor([h[-1] for h in histories])
        return torch.log_softmax(self.table[last] / temperature, dim=1)


def _trace(src, n=400, T=300):
    p, q, s = Fake(0), Fake(1), Fake(2)
    turns = E.Turns([("a", [1]), ("b", [2, 3])], turn_len=20)
    return E.run(p, q, s, turns, n, T, src, seed=0, log_every=0)


def test_factor_means_are_one_under_p():
    r = _trace(E.always("p"))
    keys = ["q_k1", "q_k5", "q_k20", "s_k5", "s_k20", "tilt0.25", "tilt-0.5", "tilt0.25_k20"]
    for k in keys + ["q", "s"]:
        lf = r["logq"] - r["logp"] if k == "q" else r["logs"] - r["logp"] if k == "s" else r[k]
        m, se = np.exp(lf).mean(), np.exp(lf).std() / np.sqrt(lf.size)
        assert abs(m - 1) < 5 * se + 1e-3, (k, m, se)


def test_coarsened_oracle_growth_is_monotone_in_k():
    r = _trace(E.always("q"))
    g = [r[f"q_k{k}"].mean() for k in (1, 5, 20)] + [(r["logq"] - r["logp"]).mean()]
    assert g[0] <= g[1] + .02 <= g[2] + .04 and g[2] <= g[3] + .02


def test_renyi_half_below_kl_and_empirical_drift_matches_kl():
    r = _trace(E.always("q"))
    assert (r["d_half"] <= r["kl_qp"] + 1e-3).all()
    assert abs((r["logq"] - r["logp"]).mean() - r["kl_qp"].mean()) < .05


def test_change_at_snaps_to_turn_boundary():
    r = _trace(E.change_at(50), n=20, T=120)
    nu = r["src"].argmax(1)
    assert (nu >= 50).all() and (nu <= 70).all()


def test_entropy_terms():
    lp = torch.log(torch.tensor([[.5, .25, .25]]))
    h, v = entropy_terms(lp)
    assert abs(h.item() - 1.0397) < 1e-3 and v.item() > 0
