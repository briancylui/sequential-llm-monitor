"""Local against live-API likelihood access, on one concrete example.

Left panel: a fixed text scored token by token under two local models
(GPT-2 medium as P, GPT-2 small as Q). Local access scores any text, at
every position, under every model, with the full vocabulary.

Right panel: the first-token law of one canary prompt for four API models,
averaged over recorded calls (data/api, no new API call), as in
canary_example.py. An API reveals probabilities only for the first token of
its own reply, so no other text or position can be scored.

Pure inference on two small cached models (CPU, one short text).

Usage (from the project root):
  python experiments/access_example.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from transformers import AutoModelForCausalLM, AutoTokenizer

import canary_example

TEXT = "Reading a CSV file in Python is easy with pandas."
OUT = Path("results/figures/access_example.pdf")
# Token colours for the stacked bars; grey is the rest of the vocabulary.
TOKEN_COLS = ("#3B6FB6", "#E07B39", "#4E9A5B", "#B5475A", "#7D63A8", "#BBBBBB")
INK, INK2, GRID = "#191919", "#666666", "#e9e9e9"
P_COL, Q_COL = "#7F3C8D", "#CC79A7"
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
  words = [tok.decode([i]).strip() for i in ids[0, 1:]]
  return words, out


def main() -> None:
  words, probs = local_scores()
  fig = make_subplots(
      rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.16,
      subplot_titles=("<b>Local model</b><br>Any text, every token",
                      "<b>Live APIs</b><br>First token of own reply only"))
  x = list(range(len(words)))
  for name, colour, symbol in (("P", P_COL, "circle"),
                               ("Q", Q_COL, "square")):
    fig.add_scatter(x=x, y=probs[name], mode="lines+markers",
                    name=f"{'GPT-2 medium' if name == 'P' else 'GPT-2 small'}"
                    f" ({name})",
                    line={"color": colour, "width": 2.5},
                    marker={"symbol": symbol, "size": 12, "color": colour,
                            "line": {"width": 1.5, "color": "white"}},
                    row=1, col=1)
  fig.update_xaxes(tickvals=x, ticktext=words, tickangle=-45,
                   tickfont={"size": 22}, showgrid=False, row=1, col=1)
  fig.update_yaxes(type="log", range=[-5, 0.15], tickvals=[1e-4, 1e-2, 1],
                   ticktext=["10⁻⁴", "10⁻²", "1"],
                   title_text="Probability", row=1, col=1)

  # Right panel: the first-token law of the CSV canary for four API models,
  # averaged over calls, one stacked bar per model (Section 6.1).
  tokens = list(canary_example.TOKENS) + ["Other"]
  laws = {}
  for label, stem in canary_example.MODELS:
    probs, _ = canary_example.mean_first_token(
        canary_example.DATA / f"{stem}_logprob.jsonl", canary_example.CANARY)
    vals = [probs.get(t, 0.0) for t in tokens[:-1]]
    laws[label] = vals + [max(0.0, 1 - sum(vals))]
  models = list(laws)
  for k, (tok_name, colour) in enumerate(zip(tokens, TOKEN_COLS)):
    vals = [laws[m][k] for m in models]
    fig.add_bar(x=vals, y=models, orientation="h", marker_color=colour,
                marker_line={"color": "white", "width": 2},
                text=[tok_name if v >= 0.1 else "" for v in vals],
                textposition="inside", insidetextanchor="middle", textangle=0,
                textfont={"size": 20, "color": "white"},
                showlegend=False, row=1, col=2)
  fig.update_xaxes(range=[0, 1], tickvals=[0, 0.5, 1],
                   ticktext=["0", "0.5", "1"],
                   title_text="First-token probability", row=1, col=2)
  fig.update_yaxes(autorange="reversed", tickfont={"size": 22},
                   showgrid=False, row=1, col=2)
  fig.update_layout(
      template="plotly_white", width=900, height=430, font=FONT,
      margin={"l": 10, "r": 20, "t": 75, "b": 10}, bargap=0.3,
      barcornerradius=4,
      barmode="stack", uniformtext={"minsize": 14, "mode": "hide"},
      legend={"orientation": "h", "x": 0.27, "xanchor": "center", "traceorder": "normal",
              "y": -0.36, "yanchor": "top", "font": {"size": 22}})
  fig.update_xaxes(gridcolor=GRID, linecolor=INK2, ticks="outside")
  fig.update_yaxes(gridcolor=GRID, linecolor=INK2)
  for ann in fig.layout.annotations[:2]:
    ann.font = {"size": 23, "color": INK}
  fig.write_image(OUT)
  print("tokens:", words)
  print({k: np.round(v, 3).tolist() for k, v in probs.items()})


if __name__ == "__main__":
  main()
