"""Example of a first-token canary: one prompt, four API models.

For one canary prompt, averages the returned top-20 first-token
probabilities over all calls to each model and writes a LaTeX table body of
the most likely tokens plus an "other" bucket (the rest of the vocabulary).

Usage (from the project root):
  python experiments/canary_example.py
"""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path

DATA = Path("data/api")
OUT = Path("results/tables/canary_example.tex")
CANARY = 2  # "How do I read a CSV file in Python?"
TOKENS = ("Reading", "To", "You", "In", "**")
MODELS = (("4o 08-06", "openai_gpt-4o-2024-08-06"),
          ("4o 11-20", "openai_gpt-4o-2024-11-20"),
          ("4o-mini", "openai_gpt-4o-mini"),
          ("Llama 8B", "meta-llama_llama-3.1-8b-instruct"))


def mean_first_token(path: Path, canary: int) -> tuple[dict, int]:
  """Mean top-20 probability of each first token over calls to one model."""
  recs = [json.loads(line) for line in path.open()]
  recs = [r for r in recs if r["canary"] == canary and r.get("top")]
  acc = collections.Counter()
  for r in recs:
    for tok, lp in r["top"][0].items():
      acc[tok] += math.exp(lp) / len(recs)
  return acc, len(recs)


def main() -> None:
  cols, runs = [], []
  for _, stem in MODELS:
    probs, n = mean_first_token(DATA / f"{stem}_logprob.jsonl", CANARY)
    cols.append(probs)
    runs.append(n)
  lines = []
  for tok in TOKENS:
    label = r"\texttt{**}" if tok == "**" else rf"``{tok}''"
    lines.append(label + " & " + " & ".join(
        f"{c.get(tok, 0.0):.2f}" for c in cols) + r"\\")
  lines.append(r"Other & " + " & ".join(
      f"{max(0.0, 1 - sum(c.get(t, 0.0) for t in TOKENS)):.2f}"
      for c in cols) + r"\\")
  OUT.write_text("\n".join(lines) + "\n")
  print(OUT.read_text(), "calls:", runs)


if __name__ == "__main__":
  main()
