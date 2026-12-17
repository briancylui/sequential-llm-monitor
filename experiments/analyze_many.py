"""Detection delay against model distance over all pairs of API models.

Data: data/api_many/<model>.jsonl from experiments/collect_many.py, which
holds 50 one-token calls per canary (12 canaries) per model, each with the
sampled first token and its top-20 log-probabilities.

For every model and canary, the first REF_CALLS calls give a reference law
(median log-probability per string, as in analyze_api.py); the remaining
calls are held out and their sampled tokens form the token pool. For an
ordered pair (P, Q), the detector watches P's buckets (P's top-20 strings
plus "<other>"); its e-value for token x on canary k is

  q_k(b(x)) / p_k(b(x)),   q_k = (1 - MIX) * (Q's law on P's buckets)
                                 + MIX * p_k,

a likelihood ratio of two laws on the buckets, so a sequential e-value under
P whatever its dependence on earlier tokens. The mixture keeps q_k > 0 when Q
misses a string of P's top 20.

Two distances are reported per pair:
  * kl: the plug-in KL(q || p) of the reference laws, averaged over canaries
    (canaries are drawn uniformly, so this is the per-token KL of the
    stream). This is the model distance a monitor could compute in advance.
  * drift g and variance v of the log e-value over Q's held-out tokens (the
    canary drawn uniformly). In the resampling world below these are exact,
    so the lecture bound sup_nu D_nu <= log A / g + v / g^2 + 1 applies
    exactly whenever g > 0.

Delay: each run draws a canary uniformly and a held-out Q token of that
canary with replacement (switch at nu = 0, the worst case in
delay_bound_sim.py), and runs the e-SR and e-CUSUM statistics until they
reach A. The delay of a pair is the mean over RUNS runs with its Monte Carlo
standard error (MCSE); runs that reach CAP tokens without an alarm are
censored at CAP and the pair is flagged.

Writes results/final/delay_many.json and results/figures/delay_many.pdf.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

DATA = Path("data/api_many")
OUT = Path("results/final/delay_many.json")
FIG = Path("results/figures/delay_many.pdf")
REF_CALLS = 20
MIN_HELD_OUT = 10
N_CANARY = 12
MIX = 0.01
A = 1000.0
RUNS = 200
CAP = 20000
SEED = 0
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#1f5fae", "#C2521A"


def law(dicts: list[dict]) -> dict:
  """Median log-probability per string over calls (missing = call floor)."""
  keys = sorted({k for d in dicts for k in d})
  mat = np.array([[d.get(k, min(d.values())) for k in keys] for d in dicts])
  return dict(zip(keys, np.median(mat, axis=0)))


def load_models() -> dict:
  """Reference law and held-out tokens per model and canary."""
  models = {}
  for path in sorted(DATA.glob("*.jsonl")):
    if path.name == "pilot.jsonl":
      continue
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    recs = [r for r in recs if "error" not in r and r.get("top")
            and r.get("tokens")]
    per = {}
    for k in range(N_CANARY):
      calls = sorted((r for r in recs if r["canary"] == k),
                     key=lambda r: r["rep"])
      if len(calls) < REF_CALLS + MIN_HELD_OUT:
        break
      per[k] = {"ref": law([c["top"][0] for c in calls[:REF_CALLS]]),
                "pool": [c["tokens"][0] for c in calls[REF_CALLS:]]}
    if len(per) == N_CANARY:
      models[recs[0]["model"]] = per
  return models


def buckets(ref: dict) -> list[str]:
  return sorted(ref, key=ref.get, reverse=True)[:20]


def on_buckets(top: list[str], src: dict) -> np.ndarray:
  """A law pushed onto the buckets top + ["<other>"]."""
  probs = np.array([np.exp(src[k]) if k in src else 0.0 for k in top])
  probs = np.append(probs, max(1e-6, 1.0 - probs.sum()))
  return probs / probs.sum()


def pair_factors(p_model: dict, q_model: dict) -> tuple[float, list]:
  """Plug-in KL and per-canary log e-values of Q's held-out tokens."""
  kls, logs = [], []
  for k in range(N_CANARY):
    top = buckets(p_model[k]["ref"])
    p = on_buckets(top, p_model[k]["ref"])
    q = (1 - MIX) * on_buckets(top, q_model[k]["ref"]) + MIX * p
    kls.append(float(np.sum(q * np.log(q / p))))
    index = {s: i for i, s in enumerate(top)}
    lr = np.log(q / p)
    logs.append(np.array([lr[index.get(x, len(top))]
                          for x in q_model[k]["pool"]]))
  return float(np.mean(kls)), logs


def delays(logs: list, rng: np.random.Generator) -> dict:
  """e-SR and e-CUSUM delays from a change at time 0 (resampled tokens)."""
  pools = [np.asarray(x) for x in logs]
  sizes = np.array([len(x) for x in pools])
  flat = np.concatenate(pools)
  offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
  log_a = np.log(A)
  out = {}
  for rule in ("sr", "cusum"):
    stat = np.full(RUNS, -np.inf)
    alarm = np.full(RUNS, CAP, dtype=float)
    live = np.ones(RUNS, dtype=bool)
    for t in range(1, CAP + 1):
      idx = np.flatnonzero(live)
      if idx.size == 0:
        break
      k = rng.integers(N_CANARY, size=idx.size)
      x = flat[offsets[k] + (rng.random(idx.size) * sizes[k]).astype(int)]
      prev = stat[idx]
      base = np.logaddexp(prev, 0.0) if rule == "sr" else np.maximum(prev,
                                                                     0.0)
      stat[idx] = base + x
      hit = stat[idx] >= log_a
      alarm[idx[hit]] = t
      live[idx[hit]] = False
    out[rule] = {"mean": float(alarm.mean()),
                 "mcse": float(alarm.std(ddof=1) / np.sqrt(RUNS)),
                 "censored": int(live.sum())}
  return out


def run() -> dict:
  models = load_models()
  names = sorted(models)
  rng = np.random.default_rng(SEED)
  rows = []
  for p_name in names:
    for q_name in names:
      if p_name == q_name:
        continue
      kl, logs = pair_factors(models[p_name], models[q_name])
      draws = np.concatenate(logs)
      weights = np.concatenate([np.full(len(x), 1 / (N_CANARY * len(x)))
                                for x in logs])
      g = float(np.sum(weights * draws))
      v = float(np.sum(weights * (draws - g) ** 2))
      row = {"p": p_name, "q": q_name, "kl": kl, "g": g, "v": v,
             "first_order": float(np.log(A) / g) if g > 0 else None,
             "lecture_bound": (float(np.log(A) / g + v / g ** 2 + 1)
                               if g > 0 else None)}
      row.update(delays(logs, rng))
      rows.append(row)
    print(f"{p_name}: done", flush=True)
  return {"models": names, "A": A, "runs": RUNS, "cap": CAP, "mix": MIX,
          "ref_calls": REF_CALLS, "rows": rows}


def figure(res: dict) -> None:
  """Mean delay over the lecture bound, against the difficulty 1 / KL.

  The delay itself appears in the main distance figure
  (experiments/distance_sim.py); this panel checks the bound pair by pair.
  """
  rows = [r for r in res["rows"] if r["sr"]["censored"] == 0
          and r["cusum"]["censored"] == 0 and r["g"] > 0]
  x = 1 / np.array([r["kl"] for r in rows])
  fig = go.Figure()
  # e-CUSUM first so the e-SR points, drawn on top, stay visible.
  for rule, name, color, symbol in (("cusum", "e-CUSUM", ORANGE, "square"),
                                    ("sr", "e-SR", BLUE, "circle")):
    ratio = (np.array([r[rule]["mean"] for r in rows])
             / np.array([r["lecture_bound"] for r in rows]))
    fig.add_scatter(x=x, y=ratio, mode="markers", name=name,
                    marker={"color": color, "size": 5, "symbol": symbol,
                            "opacity": 0.4, "line": {"width": 0}})
  fig.add_hline(y=1.0, line={"color": INK, "width": 2})
  fig.add_annotation(x=np.log10(x.max()), y=1.0, text="Lecture 9 Bound",
                     showarrow=False, xanchor="right", yshift=14,
                     font={"size": 18, "color": INK})
  fig.update_xaxes(type="log", dtick=1,
                   title_text="1 / KL(Q‖P), Tokens Per Nat",
                   gridcolor=GRID, linecolor=INK2)
  fig.update_yaxes(title_text="Mean Delay / Lecture Bound", gridcolor=GRID,
                   linecolor=INK2, range=[0, 1.1])
  fig.update_layout(
      width=640, height=440, template="plotly_white",
      font={"family": "Helvetica, Arial, sans-serif", "size": 19, "color": INK},
      margin={"l": 70, "r": 20, "t": 20, "b": 20},
      legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.22,
              "yanchor": "top", "font": {"size": 18}, "itemsizing": "constant"})
  fig.write_image(FIG)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--plot", action="store_true",
                      help="Only redraw the figure from the saved JSON.")
  args = parser.parse_args()
  if not args.plot:
    OUT.write_text(json.dumps(run(), indent=1))
  figure(json.loads(OUT.read_text()))


if __name__ == "__main__":
  main()
