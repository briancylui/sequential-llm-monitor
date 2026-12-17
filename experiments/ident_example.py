"""Qualitative identification example: one answer from each candidate model.

Each of the three SmolLM2 candidates answers the same question by sampling at
temperature 1. Every answer is then scored under all three models by teacher
forcing, and the confidence sequence over {P, Q, S} (alpha = 0.05) is run on
its tokens. Inference only, on downloaded open weights.

Writes results/final/ident_example.json.

Usage: python experiments/ident_example.py [--seed 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-"
MODELS = {"P": REPO + "360M-Instruct", "Q": REPO + "135M-Instruct",
          "S": REPO + "135M"}
PROMPT = "How do tides work?"
NEW_TOKENS = 60
ALPHA = 0.05
OUT = Path("results/final")


def score(model, ids: torch.Tensor, start: int) -> np.ndarray:
  """Log-probability of each response token given its history."""
  with torch.no_grad():
    logits = model(ids[None]).logits[0].float()
  logp = torch.log_softmax(logits[:-1], -1)
  tok = ids[1:]
  out = logp[torch.arange(tok.numel()), tok]
  return out[start - 1:].cpu().numpy()


def time_to_singleton(logs: dict, truth: str) -> tuple[float, bool]:
  """First token at which the confidence set is exactly {truth}."""
  names = list(logs)
  cum = {k: np.cumsum(v) for k, v in logs.items()}
  alive = {}
  for k in names:
    others = [cum[j] for j in names if j != k]
    log_m = np.logaddexp(*others) - np.log(2) - cum[k]
    alive[k] = np.maximum.accumulate(log_m) < np.log(1 / ALPHA)
  single = alive[truth] & np.all([~alive[k] for k in names if k != truth], 0)
  t = float(single.argmax() + 1) if single.any() else float("inf")
  return t, bool(alive[truth].all())


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  tok = AutoTokenizer.from_pretrained(MODELS["P"])
  prompt = tok(f"<|im_start|>user\n{PROMPT}<|im_end|>\n<|im_start|>"
               "assistant\n", add_special_tokens=False,
               return_tensors="pt").input_ids[0]
  models = {k: AutoModelForCausalLM.from_pretrained(v).eval()
            for k, v in MODELS.items()}
  res = {"prompt": PROMPT, "answers": {}}
  for name, model in models.items():
    torch.manual_seed(args.seed)
    with torch.no_grad():
      out = model.generate(prompt[None], do_sample=True, temperature=1.0,
                           top_k=0, top_p=1.0, max_new_tokens=NEW_TOKENS,
                           pad_token_id=tok.eos_token_id)[0]
    logs = {k: score(m, out, prompt.numel()) for k, m in models.items()}
    t, kept = time_to_singleton(logs, name)
    res["answers"][name] = {
        "text": tok.decode(out[prompt.numel():], skip_special_tokens=True),
        "tokens": int(out.numel() - prompt.numel()),
        "tokens_to_singleton": t, "truth_kept": kept,
        "mean_logp": {k: float(v.mean()) for k, v in logs.items()}}
  (OUT / "ident_example.json").write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
