"""KV-cached batched inference for the final-report experiments.

Two samplers, both pure inference on downloaded open weights:

* ``blend_streams`` draws each token from Q with probability ``eps`` and from P
  otherwise (a per-token blend), scoring every token under P, Q and a
  surrogate on the realized history.
* ``request_pool`` samples many independent single-turn responses per prompt
  from one model, then teacher-forces each response under several scorers.

Local compute is throttled by the ``MODELWATCH_DUTY`` environment variable,
the fraction of wall-clock time spent computing.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

DUTY = float(os.environ.get("MODELWATCH_DUTY", "0.5"))
EPS_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0)


def _throttle(started: float) -> None:
  """Sleeps so that computing takes about ``DUTY`` of wall-clock time."""
  if DUTY < 1.0:
    time.sleep((time.time() - started) * (1.0 / DUTY - 1.0))


def _left_pad(seqs: Sequence[Sequence[int]], pad_id: int,
              device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
  """Left-pads token lists into ids and attention-mask tensors."""
  width = max(len(s) for s in seqs)
  ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
  mask = torch.zeros((len(seqs), width), dtype=torch.long)
  for i, s in enumerate(seqs):
    ids[i, width - len(s):] = torch.tensor(list(s))
    mask[i, width - len(s):] = 1
  return ids.to(device), mask.to(device)


class _Stepper:
  """Holds one model's KV cache for incremental next-token log-probs."""

  def __init__(self, model: torch.nn.Module):
    self.model = model
    self.past = None

  @torch.no_grad()
  def start(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Runs the prompt and returns next-token logits, shape (batch, vocab)."""
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                     use_cache=True)
    self.past = out.past_key_values
    return out.logits[:, -1, :].float()

  @torch.no_grad()
  def step(self, token: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Feeds one token per row and returns the next-token logits."""
    pos = mask.sum(1, keepdim=True) - 1
    out = self.model(input_ids=token[:, None], attention_mask=mask,
                     position_ids=pos, past_key_values=self.past,
                     use_cache=True)
    self.past = out.past_key_values
    return out.logits[:, -1, :].float()


def _log_probs(logits: torch.Tensor, banned: Sequence[int]) -> torch.Tensor:
  """Log-softmax after removing banned tokens (for example end-of-turn)."""
  if banned:
    logits = logits.clone()
    logits[:, list(banned)] = -float("inf")
  return F.log_softmax(logits, dim=-1)


def _blend_info(lp: torch.Tensor, lq: torch.Tensor,
                eps: float) -> torch.Tensor:
  """Returns KL(r || p) per row for r = (1 - eps) p + eps q."""
  if eps >= 1.0:
    lr = lq
  else:
    lr = torch.logaddexp(lp + np.log1p(-eps), lq + np.log(eps))
  r = lr.exp()
  terms = torch.where(r > 0, r * (lr - lp), torch.zeros_like(r))
  return terms.sum(-1)


@torch.no_grad()
def blend_streams(p_model: torch.nn.Module, q_model: torch.nn.Module,
                  s_model: torch.nn.Module | None,
                  prompts: Sequence[Sequence[int]], n_tokens: int,
                  eps: float, pad_id: int, banned: Sequence[int] = (),
                  seed: int = 0) -> dict[str, np.ndarray]:
  """Samples streams in which each token comes from Q with probability eps.

  Args:
    p_model: Claimed model P.
    q_model: Substitute model Q (same tokenizer as P).
    s_model: Optional surrogate for Q; when None, Q's scores are reused.
    prompts: One token list per stream.
    n_tokens: Number of response tokens per stream.
    eps: Per-token probability of serving the token from Q.
    pad_id: Padding token id.
    banned: Token ids removed from every law, so that streams do not end.
    seed: Seed for the coins and the sampling noise.

  Returns:
    Dict of float32 arrays of shape (n_streams, n_tokens): ``logp``, ``logq``,
    ``logs`` (scores of the served token), ``src`` (1 if served by Q),
    ``token``, ``kl_qp``, ``log1p_chi2`` (log(1 + chi^2(q || p))), and
    ``info_<e>``,
    the blend information KL(r_e || p) for every e in ``EPS_GRID``.
  """
  gen = torch.Generator().manual_seed(seed)
  device = next(p_model.parameters()).device
  ids, mask = _left_pad(prompts, pad_id, device)
  steppers = [_Stepper(m) for m in (p_model, q_model, s_model) if m is not None]
  logits = [st.start(ids, mask) for st in steppers]
  n = len(prompts)
  keys = ["logp", "logq", "logs", "src", "kl_qp", "log1p_chi2", "token"]
  keys += [f"info_{e}" for e in EPS_GRID]
  out = {k: np.zeros((n, n_tokens), dtype=np.float32) for k in keys}
  for t in range(n_tokens):
    started = time.time()
    lps = [_log_probs(x, banned) for x in logits]
    lp, lq = lps[0], lps[1]
    ls = lps[2] if s_model is not None else lq
    from_q = (torch.rand(n, generator=gen) < eps).to(device)
    lr = torch.where(from_q[:, None], lq, lp)
    u = torch.rand(lr.shape, generator=gen).to(device).clamp(min=1e-12)
    token = (lr - torch.log(-torch.log(u))).argmax(-1)
    pick = token[:, None]
    rec = {
        "logp": lp.gather(1, pick)[:, 0],
        "logq": lq.gather(1, pick)[:, 0],
        "logs": ls.gather(1, pick)[:, 0],
        "src": from_q.float(),
        "kl_qp": _blend_info(lp, lq, 1.0),
        "log1p_chi2": torch.logsumexp(
            torch.where(torch.isfinite(lq), 2.0 * lq - lp, lq), dim=-1),
        "token": token.float(),
    }
    for e in EPS_GRID:
      rec[f"info_{e}"] = _blend_info(lp, lq, e)
    for k, v in rec.items():
      out[k][:, t] = v.cpu().numpy()
    mask = torch.cat([mask, torch.ones((n, 1), dtype=mask.dtype,
                                        device=device)], dim=1)
    logits = [st.step(token, mask) for st in steppers]
    _throttle(started)
  return out


@torch.no_grad()
def sample_responses(model: torch.nn.Module, prompt: Sequence[int],
                     n: int, max_new_tokens: int, eos_id: int,
                     batch: int = 50, seed: int = 0) -> list[list[int]]:
  """Draws ``n`` independent responses to one prompt at temperature 1.

  Sampling uses the full softmax: no top-k, top-p or temperature changes.
  Each response ends at the first ``eos_id`` (kept) or at the length cap.
  """
  device = next(model.parameters()).device
  torch.manual_seed(seed)
  responses = []
  for start in range(0, n, batch):
    started = time.time()
    b = min(batch, n - start)
    ids = torch.tensor([list(prompt)] * b, device=device)
    seq = model.generate(ids, attention_mask=torch.ones_like(ids),
                         do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                         max_new_tokens=max_new_tokens, eos_token_id=eos_id,
                         pad_token_id=eos_id)
    for row in seq[:, ids.shape[1]:].tolist():
      cut = row.index(eos_id) + 1 if eos_id in row else len(row)
      responses.append(row[:cut])
    _throttle(started)
  return responses


@torch.no_grad()
def score_responses(model: torch.nn.Module, prompt: Sequence[int],
                    responses: Sequence[Sequence[int]], pad_id: int,
                    batch: int = 50) -> np.ndarray:
  """Teacher-forced log-likelihood of each response given the prompt.

  Returns:
    Array of shape (len(responses),), the sum of log p over response tokens.
  """
  device = next(model.parameters()).device
  totals = []
  for start in range(0, len(responses), batch):
    started = time.time()
    chunk = responses[start:start + batch]
    seqs = [list(prompt) + list(r) for r in chunk]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
      ids[i, :len(s)] = torch.tensor(s)
      mask[i, :len(s)] = 1
    ids, mask = ids.to(device), mask.to(device)
    logits = model(input_ids=ids, attention_mask=mask).logits.float()
    logp = F.log_softmax(logits[:, :-1], dim=-1)
    tok_lp = logp.gather(2, ids[:, 1:, None])[..., 0]
    for i, r in enumerate(chunk):
      lo = len(prompt) - 1
      totals.append(float(tok_lp[i, lo:lo + len(r)].sum()))
    _throttle(started)
  return np.asarray(totals)
