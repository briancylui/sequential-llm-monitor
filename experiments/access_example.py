"""Local against live-API likelihood access, on one concrete example.

Left panel: a fixed text scored token by token under two local models
(GPT-2 medium as P, GPT-2 small as Q). Local access scores any text, at
every position, under every model, with the full vocabulary.

Right panel: one recorded call to gpt-4o-2024-08-06 on a canary prompt
(data/api, no new API call). The API reveals only the top-20 probabilities
of its own first sampled token; the rest of the vocabulary is one "other"
bucket, and no other text or position can be scored.

Pure inference on two small cached models (CPU, one short text).

Usage (from the project root):
  python experiments/access_example.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from transformers import AutoModelForCausalLM, AutoTokenizer

TEXT = "Reading a CSV file in Python is easy with pandas."
API_FILE = Path("data/api/openai_gpt-4o-2024-08-06_logprob.jsonl")
CANARY, REP = 2, 0  # "How do I read a CSV file in Python?", first call.
SHOW = 8  # Listed tokens drawn individually; the rest are summed.
OUT = Path("results/figures/access_example.pdf")
INK, INK2, GRID = "#191919", "#666666", "#e9e9e9"
P_COL, Q_COL, API_COL, OTHER = "#7F3C8D", "#CC79A7", "#56B4E9", "#BBBBBB"
FONT = {"family": "Helvetica, Arial, sans-serif", "size": 25, "color": INK}


def local_scores() -> tuple[list[str], dict]:
  """Per-token probability of TEXT under GPT-2 medium (P) and small (Q)."""
  tok = AutoTokenizer.from_pretrained("gpt2")
  ids = tok(tok.bos_token + TEXT, return_tensors="pt").input_ids
  out = {}
  for name, repo in (("P", "gpt2-medium"), ("Q", "gpt2")):
    # float64: this machine's CPU float32 matmul returns NaN in the output
    # layer of GPT-2 medium; one short text makes the cost negligible.
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.float64).eval()
    with torch.no_grad():
      logp = torch.log_softmax(model(ids).logits[0, :-1], -1)
    out[name] = logp.gather(1, ids[0, 1:, None])[:, 0].exp().numpy()
  words = [tok.decode([i]).replace(" ", "·") for i in ids[0, 1:]]
  return words, out


def api_call() -> tuple[str, list[tuple[str, float]]]:
  """The sampled first token and its top-20 list from one recorded call."""
  for line in API_FILE.open():
    r = json.loads(line)
    if r["canary"] == CANARY and r["rep"] == REP:
      top = sorted(((t, math.exp(lp)) for t, lp in r["top"][0].items()),
                   key=lambda x: -x[1])
      return r["tokens"][0], top
  raise ValueError("call not found")


def main() -> None:
  words, probs = local_scores()
  sampled, top = api_call()
  fig = make_subplots(
      rows=1, cols=2, column_widths=[0.56, 0.44], horizontal_spacing=0.17,
      subplot_titles=("Local: Any Text, Every Token",
                      "API: Own First Token, Top 20"))
  x = list(range(len(words)))
  for name, colour, symbol in (("P", P_COL, "circle"),
                               ("Q", Q_COL, "square")):
    fig.add_scatter(x=x, y=probs[name], mode="lines+markers",
                    name=f"{'GPT-2 Medium' if name == 'P' else 'GPT-2 Small'}"
                    f" ({name})",
                    line={"color": colour, "width": 2},
                    marker={"symbol": symbol, "size": 13, "color": colour,
                            "line": {"width": 1.5, "color": "white"}},
                    row=1, col=1)
  fig.update_xaxes(tickvals=x, ticktext=words, tickangle=-50,
                   tickfont={"size": 21, "family": "Courier New, monospace"},
                   row=1, col=1)
  fig.update_yaxes(type="log", range=[-5, 0.1], tickvals=[1e-4, 1e-2, 1],
                   ticktext=["10⁻⁴", "10⁻²", "1"],
                   title_text="Probability of Each Token", row=1, col=1)

  shown = top[:SHOW]
  listed_rest = sum(p for _, p in top[SHOW:])
  unlisted = max(0.0, 1 - sum(p for _, p in top))
  labels = [t.replace(" ", "·").replace("\n", "\\n") for t, _ in shown]
  labels += [f"+{len(top) - SHOW} Listed", "Other"]
  values = [p for _, p in shown] + [listed_rest, unlisted]
  colours = [API_COL if t == sampled else "#A9D5F2" for t, _ in shown]
  colours += [OTHER, OTHER]
  fig.add_bar(x=values, y=labels, orientation="h", marker_color=colours,
              base=1e-12,
              showlegend=False, row=1, col=2)
  fig.add_annotation(x=math.log10(values[0]), y=labels[0], text="Sampled",
                     showarrow=False, xanchor="right", xshift=-6,
                     font={"size": 20, "color": "white"}, row=1, col=2)
  fig.update_xaxes(type="log", range=[-12, 0.05], tickvals=[1e-12, 1e-6, 1],
                   ticktext=["10⁻¹²", "10⁻⁶", "1"],
                   title_text="Probability", row=1, col=2)
  fig.update_yaxes(autorange="reversed", tickmode="array", tickvals=labels,
                   ticktext=labels,
                   tickfont={"size": 18, "family": "Courier New, monospace"},
                   row=1, col=2)
  fig.update_layout(
      template="plotly_white", width=1000, height=470, font=FONT,
      margin={"l": 10, "r": 20, "t": 45, "b": 10}, bargap=0.25,
      legend={"orientation": "h", "x": 0.3, "xanchor": "center",
              "y": -0.5, "yanchor": "top"})
  fig.update_xaxes(gridcolor=GRID, linecolor=INK2, ticks="outside")
  fig.update_yaxes(gridcolor=GRID, linecolor=INK2)
  for ann in fig.layout.annotations[:2]:
    ann.font = {"size": 25, "color": INK}
  fig.write_image(OUT)
  print("tokens:", words)
  print({k: np.round(v, 3).tolist() for k, v in probs.items()})
  print("sampled:", sampled, "listed mass:", round(1 - unlisted, 6))


if __name__ == "__main__":
  main()
