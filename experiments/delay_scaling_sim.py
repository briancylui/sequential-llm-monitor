"""Detection delay against the threshold A and the difficulty 1 / g.

The first-order law D ~ log A / g, with g = KL(Q || P), is linear in each
argument with the other fixed: in log A with slope 1 / g, and in 1 / g with
slope log A. This Monte Carlo draws both lines.

Setting as in delay_bound_sim.py: tokens are i.i.d. from a categorical law P
on V symbols, Q is P tilted to a target KL(Q || P), and the e-value is the
oracle likelihood ratio q / p. The switch is at the first token (nu = 0, the
worst case for both rules). Each run records the first time the e-SR and
e-CUSUM statistics cross every threshold in A_GRID, so one stream serves all
thresholds. Delays are means over RUNS runs with their Monte Carlo standard
errors (MCSE).

Writes results/final/delay_scaling.json and results/figures/delay_scaling.pdf.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from delay_bound_sim import V, eps_for, kl, models, tilt

OUT = Path("results/final/delay_scaling.json")
FIG = Path("results/figures/delay_scaling.pdf")
RUNS = 2000
A_GRID = np.array([1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
G_GRID = np.array([0.05, 0.1, 0.2, 0.5, 1.0])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# Sequential blue, light to dark; five steps for g, six for A.
RAMP5 = ("#7eaee8", "#4f8fdc", "#2f6fc0", "#1f5fae", "#0b3d91")
RAMP6 = ("#b9d5f5", "#8ab8ec", "#5b98de", "#3478c8", "#1f5fae", "#0b3d91")


def crossing_times(llr: np.ndarray, q: np.ndarray, horizon: int,
                   rng: np.random.Generator) -> dict:
  """First times e-SR and e-CUSUM reach each A; horizon + 1 if never."""
  inc = llr[rng.choice(V, size=(RUNS, horizon), p=q)]
  log_a = np.log(A_GRID)
  log_m = np.full(RUNS, -np.inf)  # e-SR, M_0 = 0.
  log_w = np.zeros(RUNS)          # e-CUSUM, W_0 = 1.
  t_sr = np.full((RUNS, log_a.size), horizon + 1)
  t_cu = np.full((RUNS, log_a.size), horizon + 1)
  for t in range(horizon):
    log_m = inc[:, t] + np.logaddexp(log_m, 0.0)
    log_w = inc[:, t] + np.maximum(log_w, 0.0)
    t_sr = np.where((t_sr > horizon) & (log_m[:, None] >= log_a), t + 1,
                    t_sr)
    t_cu = np.where((t_cu > horizon) & (log_w[:, None] >= log_a), t + 1,
                    t_cu)
    if (t_sr <= horizon).all() and (t_cu <= horizon).all():
      break
  return {"sr": t_sr, "cusum": t_cu}


def summary(t: np.ndarray, horizon: int) -> list[dict]:
  """Mean delay, MCSE and censored count for each threshold."""
  out = []
  for col in t.T:
    d = col.astype(float)
    out.append({"mean": float(d.mean()),
                "mcse": float(d.std(ddof=1) / np.sqrt(d.size)),
                "censored": int(np.sum(col > horizon))})
  return out


def simulate() -> dict:
  p, direction = models()
  rng = np.random.default_rng(2)
  rows = []
  for target in G_GRID:
    q = tilt(p, direction, eps_for(p, direction, target))
    llr = np.log(q / p)
    g = kl(q, p)
    v = float(q @ (llr - g) ** 2)
    horizon = int(3 * (np.log(A_GRID[-1]) / g + v / g**2)) + 200
    times = crossing_times(llr, q, horizon, rng)
    rows.append({"g": g, "v": v, "horizon": horizon,
                 "sr": summary(times["sr"], horizon),
                 "cusum": summary(times["cusum"], horizon)})
    print(f"g={g:.3f}  e-SR={[round(s['mean'], 1) for s in rows[-1]['sr']]}",
          flush=True)
  return {"A": A_GRID.tolist(), "runs": RUNS, "V": V, "rows": rows}


def figure(res: dict) -> None:
  """Left: delay against A (log axis), slope 1 / g. Right: against 1 / g.

  Filled markers are e-CUSUM, open markers e-SR, and dotted lines the
  first-order law log A / g; each line is labelled at its right end.
  """
  rows = res["rows"]
  a = np.array(res["A"])
  g = np.array([r["g"] for r in rows])
  fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.14,
                      subplot_titles=("Against A (Slope 1 / g)",
                                      "Against 1 / g (Slope log A)"))

  def points(x, rule_vals, color, col, show):
    for rule, symbol, name in (("cusum", "circle", "e-CUSUM"),
                               ("sr", "circle-open", "e-SR")):
      m = np.array([v["mean"] for v in rule_vals[rule]])
      e = np.array([v["mcse"] for v in rule_vals[rule]])
      fig.add_scatter(x=x, y=m, mode="markers",
                      error_y={"type": "data", "array": 2 * e,
                               "color": color},
                      marker={"color": color, "size": 11, "symbol": symbol,
                              "line": {"width": 2, "color": color}},
                      name=name, showlegend=show, legendgroup=rule,
                      row=1, col=col)

  dense_a = np.geomspace(a[0], a[-1], 50)
  shifts = (0, 0, 0, 8, -6)
  for k, (r, color) in enumerate(zip(rows, RAMP5)):
    fig.add_scatter(x=dense_a, y=np.log(dense_a) / r["g"], mode="lines",
                    line={"color": color, "dash": "dash", "width": 2.5},
                    name="First Order log A / g", showlegend=k == 0,
                    legendgroup="fo", row=1, col=1)
    points(a, r, color, 1, False)
    fig.add_annotation(x=np.log10(a[-1]), y=np.log(a[-1]) / r["g"],
                       text=f"g = {r['g']:.2g}", showarrow=False,
                       xanchor="left", xshift=8, yshift=shifts[k],
                       font={"size": 20, "color": color}, row=1, col=1)
  x = 1 / g
  dense_x = np.linspace(0, x.max(), 50)
  for j, color in enumerate(RAMP6):
    fig.add_scatter(x=dense_x, y=np.log(a[j]) * dense_x, mode="lines",
                    line={"color": color, "dash": "dash", "width": 2.5},
                    showlegend=False, row=1, col=2)
    vals = {rule: [r[rule][j] for r in rows] for rule in ("cusum", "sr")}
    points(x, vals, color, 2, j == len(RAMP6) - 1)
    fig.add_annotation(x=x.max(), y=np.log(a[j]) * x.max(),
                       text=f"A = 10<sup>{int(round(np.log10(a[j])))}</sup>",
                       showarrow=False, xanchor="left", xshift=8,
                       font={"size": 20, "color": color}, row=1, col=2)
  fig.update_xaxes(type="log", dtick=1, exponentformat="power",
                   range=[0.9, 6.1], title_text="Threshold A (Log Scale)",
                   gridcolor=GRID, linecolor=INK2, row=1, col=1)
  fig.update_xaxes(title_text="1 / KL(Q‖P) (Tokens/Nat)", gridcolor=GRID,
                   linecolor=INK2, range=[0, 20.5], row=1, col=2)
  fig.update_yaxes(title_text="Detection Delay (Tokens)", gridcolor=GRID,
                   linecolor=INK2, range=[0, 290], row=1, col=1)
  fig.update_yaxes(gridcolor=GRID, linecolor=INK2, range=[0, 290],
                   row=1, col=2)
  fig.update_layout(
      width=1000, height=520, template="plotly_white",
      font={"family": "Helvetica, Arial, sans-serif", "size": 24, "color": INK},
      margin={"l": 80, "r": 110, "t": 40, "b": 20},
      legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.2,
              "yanchor": "top", "font": {"size": 22}})
  for ann in fig.layout.annotations[:2]:
    ann.font = {"size": 24}
  fig.write_image(FIG)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--plot", action="store_true",
                      help="Redraw the figure from the saved JSON only.")
  args = parser.parse_args()
  if args.plot:
    res = json.loads(OUT.read_text())
  else:
    res = simulate()
    OUT.write_text(json.dumps(res, indent=1))
  figure(res)


if __name__ == "__main__":
  main()
