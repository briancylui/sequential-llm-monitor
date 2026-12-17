"""Paired inference: sample each stream from its current source while scoring every token
under the reference p, the true alternative q, and a surrogate s on the same history.

The output is a dict of (n_streams, n_tokens) float32 arrays, so that all detectors can be
replayed offline on identical streams.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from .models import CondModel, entropy_terms

# Fraction of wall-clock time spent computing; the rest idles so the laptop stays cool.
DUTY = float(os.environ.get("MODELWATCH_DUTY", "0.5"))
TILT_GRID = (-0.5, -0.25, -0.1, 0.1, 0.25, 0.5)
TOPK = (1, 5, 20)


@dataclass
class Turns:
    """Multi-turn structure. ``openers`` is [(domain, token_ids)]. ``eos`` ends a turn early."""
    openers: list[tuple[str, list[int]]]
    turn_len: int = 48
    eos: set[int] = field(default_factory=set)


def _coarse(logr: torch.Tensor, top_idx: torch.Tensor) -> torch.Tensor:
    """log r over the buckets top-k(p) + {other}; shape (B, k+1)."""
    r = logr.exp()
    top = r.gather(1, top_idx)
    rest = (1.0 - top.sum(1, keepdim=True)).clamp(min=1e-9)
    return torch.cat([top, rest], dim=1).log()


@torch.no_grad()
def run(p: CondModel, q: CondModel, s: CondModel | None, turns: Turns, n_streams: int, n_tokens: int,
        source: Callable[[int, int, int, np.random.Generator], str], temperature: float = 1.0,
        seed: int = 0, log_every: int = 250) -> dict[str, np.ndarray]:
    """``source(stream, token_t, turn, rng)`` returns 'p' or 'q' at the first token of each turn."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    B, T = n_streams, n_tokens
    keys = ["token", "src", "logp", "logq", "logs", "H", "V", "kl_qp", "kl_pq", "d_half", "tv",
            "kl_qs", "r_half_s", "turn", "domain", "pmax"]
    keys += [f"tilt{th}" for th in TILT_GRID]
    keys += [f"q_k{k}" for k in TOPK] + [f"s_k{k}" for k in TOPK] + [f"tilt{th}_k20" for th in TILT_GRID]
    out = {k: np.zeros((B, T), dtype=np.float32) for k in keys}
    hist, left, turn, src, dom = [None] * B, [0] * B, [0] * B, ["p"] * B, [0] * B
    domains = sorted({d for d, _ in turns.openers})
    dom_idx = {d: i for i, d in enumerate(domains)}

    def new_turn(i: int, t: int):
        d, ids = turns.openers[rng.integers(len(turns.openers))]
        hist[i] = (hist[i] or []) + list(ids)
        left[i] = turns.turn_len
        turn[i] += 1
        dom[i] = dom_idx[d]
        src[i] = source(i, t, turn[i], rng)

    for i in range(B):
        new_turn(i, 0)
    t0 = time.time()
    for t in range(T):
        t_step = time.time()
        lp = p.log_probs(hist, temperature)
        lq = q.log_probs(hist, temperature)
        ls = s.log_probs(hist, temperature) if s is not None else lq
        is_q = torch.tensor([x == "q" for x in src], device=lp.device)
        lr = torch.where(is_q[:, None], lq, lp)
        g = -torch.log(-torch.log(torch.rand_like(lr).clamp(min=1e-10)))
        x = (lr + g).argmax(-1)
        xi = x[:, None]

        H, V = entropy_terms(lp)
        pv, qv = lp.exp(), lq.exp()
        rec = {
            "token": x.float(), "src": is_q.float(), "H": H, "V": V,
            "logp": lp.gather(1, xi)[:, 0], "logq": lq.gather(1, xi)[:, 0], "logs": ls.gather(1, xi)[:, 0],
            "kl_qp": (qv * (lq - lp)).sum(1), "kl_pq": (pv * (lp - lq)).sum(1),
            "d_half": -2.0 * torch.log((0.5 * (lp + lq)).exp().sum(1).clamp(max=1.0)),
            "tv": 0.5 * (pv - qv).abs().sum(1),
            "kl_qs": (qv * (lq - ls)).sum(1),
            # R_t(1/2) for the surrogate: -2 log E_q[(p/s)^{1/2}]
            "r_half_s": -2.0 * torch.log((qv * (0.5 * (lp - ls)).exp()).sum(1)),
            "pmax": pv.max(1).values,
        }
        for th in TILT_GRID:
            psi = torch.logsumexp((1.0 + th) * lp, dim=1)
            rec[f"tilt{th}"] = th * rec["logp"] - psi
        top_k_max = max(TOPK)
        order = lp.topk(top_k_max, dim=1).indices
        for k in TOPK:
            ti = order[:, :k]
            cp, cq, cs = _coarse(lp, ti), _coarse(lq, ti), _coarse(ls, ti)
            pos = (ti == xi).float()
            bucket = (pos.argmax(1) * pos.any(1).long() + k * (~pos.any(1).bool()).long())[:, None]
            rec[f"q_k{k}"] = (cq - cp).gather(1, bucket)[:, 0]
            rec[f"s_k{k}"] = (cs - cp).gather(1, bucket)[:, 0]
            if k == 20:
                for th in TILT_GRID:
                    psi = torch.logsumexp((1.0 + th) * cp, dim=1)
                    rec[f"tilt{th}_k20"] = th * cp.gather(1, bucket)[:, 0] - psi
        for k_, v in rec.items():
            out[k_][:, t] = v.detach().cpu().numpy()
        out["turn"][:, t] = turn
        out["domain"][:, t] = dom
        xs = x.tolist()
        for i in range(B):
            hist[i].append(xs[i])
            left[i] -= 1
            if left[i] <= 0 or xs[i] in turns.eos:
                new_turn(i, t + 1)
            if len(hist[i]) > 4096:
                hist[i] = hist[i][-2048:]
        if DUTY < 1:
            time.sleep((time.time() - t_step) * (1 / DUTY - 1))
        if log_every and (t + 1) % log_every == 0:
            print(f"  t={t+1}/{T} {time.time()-t0:.0f}s", flush=True)
    out["domains"] = np.array(domains)
    return out


def change_at(nu: int):
    """Switch at the first turn boundary at or after token nu (providers switch per request)."""
    return lambda i, t, turn, rng: "q" if t >= nu else "p"


def always(s: str):
    return lambda i, t, turn, rng: s


def per_turn_mix(eps: float):
    """Stealth attack: each turn is served by Q with probability eps."""
    return lambda i, t, turn, rng: "q" if rng.random() < eps else "p"
