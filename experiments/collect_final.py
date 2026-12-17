"""Collects the final-report traces by pure inference on open weights.

Usage:
  python experiments/collect_final.py pools [--n 300] [--max-new 64]
  python experiments/collect_final.py blend [--eps 0 0.1 ...] [--streams 48]
      [--tokens 512]

``pools`` writes data/final/pools.npz: for each of 12 canary prompts, responses
sampled from P and from Q, with teacher-forced log-likelihoods under P, Q and
the surrogate S, and a black-box proxy score from GPT-2.

``blend`` writes data/final/blend_<eps>.npz: per-token blends of P and Q.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from modelwatch import fastgen
from modelwatch.prompts import PROMPTS

REPO = "HuggingFaceTB/SmolLM2-"
P_REPO, Q_REPO, S_REPO = (REPO + "360M-Instruct", REPO + "135M-Instruct",
                          REPO + "135M")
PROXY_REPO = "gpt2"
OUT_DIR = Path("data/final")
DEVICE = ("mps" if torch.backends.mps.is_available() else "cpu")
CANARIES_PER_DOMAIN = 3


def _load(repo: str) -> torch.nn.Module:
  """Loads a causal LM in float32 on the local device, in eval mode."""
  model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32)
  return model.to(DEVICE).eval()


def _chat_ids(tok, text: str) -> list[int]:
  """Token ids of a single-turn chat prompt ending at the assistant tag."""
  chat = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
  return tok(chat, add_special_tokens=False).input_ids


def canaries() -> list[tuple[str, str]]:
  """Returns (domain, prompt) pairs: the first prompts of each domain."""
  return [(d, p) for d in PROMPTS for p in PROMPTS[d][:CANARIES_PER_DOMAIN]]


@torch.no_grad()
def _proxy_scores(proxy, proxy_tok, prompt: str,
                  texts: list[str]) -> np.ndarray:
  """Mean GPT-2 log-likelihood per token of each response text."""
  ctx = proxy_tok(f"Question: {prompt}\nAnswer:").input_ids
  out = []
  for text in texts:
    resp = proxy_tok(" " + text).input_ids[:96] or [proxy_tok.eos_token_id]
    ids = torch.tensor([ctx + resp], device=DEVICE)
    logp = torch.log_softmax(proxy(ids).logits[0, :-1].float(), -1)
    tok_lp = logp.gather(1, ids[0, 1:, None])[:, 0][len(ctx) - 1:]
    out.append(float(tok_lp.mean()))
  return np.asarray(out)


def collect_pools(n: int, max_new: int) -> None:
  """Samples and scores the canary response pools."""
  tok = AutoTokenizer.from_pretrained(P_REPO)
  eos = tok.convert_tokens_to_ids("<|im_end|>")
  models = {"p": _load(P_REPO), "q": _load(Q_REPO), "s": _load(S_REPO)}
  proxy = _load(PROXY_REPO)
  proxy_tok = AutoTokenizer.from_pretrained(PROXY_REPO)
  rec = {k: [] for k in ("canary", "source", "logp", "logq", "logs",
                         "proxy", "n_tok", "n_char")}
  texts = []
  for c, (dom, prompt) in enumerate(canaries()):
    started = time.time()
    ids = _chat_ids(tok, prompt)
    for src in ("p", "q"):
      resp = fastgen.sample_responses(models[src], ids, n, max_new, eos,
                                      seed=1000 * c + (src == "q"))
      scores = {k: fastgen.score_responses(m, ids, resp, eos)
                for k, m in models.items()}
      dec = [tok.decode(r, skip_special_tokens=True) for r in resp]
      rec["proxy"].append(_proxy_scores(proxy, proxy_tok, prompt, dec))
      for k in ("p", "q", "s"):
        rec[f"log{k}"].append(scores[k])
      rec["canary"].append(np.full(n, c))
      rec["source"].append(np.full(n, int(src == "q")))
      rec["n_tok"].append(np.array([len(r) for r in resp]))
      rec["n_char"].append(np.array([len(t) for t in dec]))
      texts += dec
    print(f"[pools] canary {c} ({dom}) in {time.time() - started:.0f}s",
          flush=True)
  arrays = {k: np.concatenate(v) for k, v in rec.items()}
  arrays["prompts"] = np.array([p for _, p in canaries()])
  arrays["domains"] = np.array([d for d, _ in canaries()])
  arrays["texts"] = np.array(texts)
  np.savez_compressed(OUT_DIR / "pools.npz", **arrays)


def collect_blend(eps_list: list[float], streams: int, tokens: int) -> None:
  """Samples per-token blend streams for each eps."""
  tok = AutoTokenizer.from_pretrained(P_REPO)
  eos = tok.convert_tokens_to_ids("<|im_end|>")
  p, q, s = _load(P_REPO), _load(Q_REPO), _load(S_REPO)
  all_prompts = [p_ for d in PROMPTS for p_ in PROMPTS[d]]
  prompts = [_chat_ids(tok, all_prompts[i % len(all_prompts)])
             for i in range(streams)]
  for eps in eps_list:
    started = time.time()
    res = fastgen.blend_streams(p, q, s, prompts, tokens, eps, pad_id=eos,
                                banned=(eos, tok.eos_token_id),
                                seed=int(eps * 1000) + 7)
    np.savez_compressed(OUT_DIR / f"blend_{eps}.npz", **res)
    print(f"[blend] eps={eps} {streams}x{tokens} in "
          f"{time.time() - started:.0f}s, mean KL(q||p)="
          f"{res['kl_qp'].mean():.3f}", flush=True)


def main() -> None:
  """Parses arguments and runs one collection."""
  parser = argparse.ArgumentParser()
  parser.add_argument("what", choices=("pools", "blend"))
  parser.add_argument("--n", type=int, default=300)
  parser.add_argument("--max-new", type=int, default=64)
  parser.add_argument("--eps", type=float, nargs="+",
                      default=[0.0, 0.1, 0.2, 0.35, 0.5, 1.0])
  parser.add_argument("--streams", type=int, default=48)
  parser.add_argument("--tokens", type=int, default=512)
  args = parser.parse_args()
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  if args.what == "pools":
    collect_pools(args.n, args.max_new)
  else:
    collect_blend(args.eps, args.streams, args.tokens)


if __name__ == "__main__":
  main()
