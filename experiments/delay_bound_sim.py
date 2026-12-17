"""Worst-case detection delay against model distance, with the e-SR bound.

Monte Carlo check of the delay bound for e-detectors under i.i.d.
post-change increments (STATS 323 lecture notes, Lecture 9, Section 6):

  sup_nu D_nu(T_A) <= log A / g + v / g^2 + 1,

where D_nu(T) = E_nu[T - nu | T > nu], g = KL(Q || P) is the mean and v the
variance of the log likelihood ratio log q(X)/p(X) under Q. The paper's
Theorem "Delay in the information clock" gives a second bound,
min over theta of log A / R + 2 + 1 / (theta R), with R the order-(1 - theta)
Renyi rate; both are drawn.

Setting: tokens are i.i.d. from a categorical law on V symbols. P is fixed;
Q_eps is P tilted by exp(eps * G) for a fixed Gaussian vector G, with eps set
by bisection to hit a grid of KL(Q || P) values. The e-value is the oracle
likelihood ratio q/p. For every distance and change time nu, independent runs
draw nu tokens from P and then tokens from Q until the e-SR and e-CUSUM
statistics reach A. D_nu is the mean of T - nu over runs with T > nu, with
its Monte Carlo standard error (MCSE); the supremum over nu is estimated by
the largest of these means.

Writes results/final/delay_bound.json and results/figures/delay_bound.pdf.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUT = Path("results/final/delay_bound.json")
FIG = Path("results/figures/delay_bound.pdf")
V = 16
A = 1000.0
RUNS = 2000
NUS = (0, 50, 200, 500)
TARGET_KL = np.geomspace(0.01, 2.0, 10)
THETAS = np.linspace(0.005, 0.95, 400)  # R(1) = 0 always.
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ORANGE = "#C2521A"
RAMP = ("#b9d5f5", "#7eaee8", "#3f7fd0", "#1f5fae")  # Light to dark by nu.


def models(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
  """Returns the reference law P and the tilt direction G."""
  rng = np.random.default_rng(seed)
  return rng.dirichlet(np.full(V, 0.5)), rng.standard_normal(V)


def tilt(p: np.ndarray, g: np.ndarray, eps: float) -> np.ndarray:
  w = p * np.exp(eps * g)
  return w / w.sum()


def kl(a: np.ndarray, b: np.ndarray) -> float:
  return float(np.sum(a * np.log(a / b)))


def eps_for(p: np.ndarray, g: np.ndarray, target: float) -> float:
  """Bisection for the tilt with KL(Q || P) equal to target."""
  lo, hi = 0.0, 50.0
  for _ in range(100):
    mid = 0.5 * (lo + hi)
    if kl(tilt(p, g, mid), p) < target:
      lo = mid
    else:
      hi = mid
  return 0.5 * (lo + hi)


def bounds(p: np.ndarray, q: np.ndarray) -> dict:
  """Growth, variance, the Lecture 9 bound and the information-clock bound."""
  llr = np.log(q / p)
  g = float(q @ llr)
  v = float(q @ (llr - g) ** 2)
  lecture = np.log(A) / g + v / g**2 + 1.0
  # R(theta) = -(1/theta) log E_q[(p/q)^theta], the Renyi rate of order
  # 1 - theta; Theorem "Delay in the information clock", constant-rate case.
  rates = np.array([-np.log(q @ np.exp(-t * llr)) / t for t in THETAS])
  ours = np.log(A) / rates + 2.0 + 1.0 / (THETAS * rates)
  return {"g": g, "v": v, "first_order": float(np.log(A) / g),
          "lecture_bound": float(lecture),
          "info_clock_bound": float(ours.min())}


def alarm_times(p: np.ndarray, q: np.ndarray, nu: int, horizon: int,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  """First times e-SR and e-CUSUM reach A; horizon + 1 marks no alarm."""
  llr = np.log(q / p)
  steps = nu + horizon
  tokens = np.concatenate([
      rng.choice(V, size=(RUNS, nu), p=p),
      rng.choice(V, size=(RUNS, horizon), p=q)], axis=1)
  inc = llr[tokens]
  log_a = np.log(A)
  log_m = np.full(RUNS, -np.inf)   # e-SR, M_0 = 0.
  log_w = np.zeros(RUNS)           # e-CUSUM, W_0 = 1.
  t_sr = np.full(RUNS, steps + 1)
  t_cu = np.full(RUNS, steps + 1)
  for t in range(steps):
    log_m = inc[:, t] + np.logaddexp(log_m, 0.0)
    log_w = inc[:, t] + np.maximum(log_w, 0.0)
    t_sr = np.where((t_sr > steps) & (log_m >= log_a), t + 1, t_sr)
    t_cu = np.where((t_cu > steps) & (log_w >= log_a), t + 1, t_cu)
    if (t_sr <= steps).all() and (t_cu <= steps).all():
      break
  return t_sr, t_cu


def conditional_delay(t: np.ndarray, nu: int, steps: int) -> dict:
  """Mean of T - nu over runs with T > nu, its MCSE and censoring."""
  live = t > nu
  d = (t[live] - nu).astype(float)
  return {"mean": float(d.mean()),
          "mcse": float(d.std(ddof=1) / np.sqrt(d.size)),
          "n": int(d.size), "censored": int(np.sum(t[live] > steps))}


def simulate() -> dict:
  p, direction = models()
  rng = np.random.default_rng(1)
  rows = []
  for target in TARGET_KL:
    q = tilt(p, direction, eps_for(p, direction, target))
    row = bounds(p, q)
    horizon = int(6 * row["lecture_bound"]) + 200
    for nu in NUS:
      t_sr, t_cu = alarm_times(p, q, nu, horizon, rng)
      row[f"sr_{nu}"] = conditional_delay(t_sr, nu, nu + horizon)
      row[f"cusum_{nu}"] = conditional_delay(t_cu, nu, nu + horizon)
    for rule in ("sr", "cusum"):
      best = max(NUS, key=lambda n, r=rule: row[f"{r}_{n}"]["mean"])
      row[f"{rule}_sup"] = dict(row[f"{rule}_{best}"], nu=best)
    rows.append(row)
    print(f"g={row['g']:.3f}  sup e-SR={row['sr_sup']['mean']:.1f} "
          f"(nu={row['sr_sup']['nu']})  bound={row['lecture_bound']:.1f}")
  return {"A": A, "runs": RUNS, "nus": list(NUS), "V": V, "rows": rows}


def figure(res: dict) -> None:
  """Delay against the difficulty 1 / KL(Q || P): raw and relative to log A/g.

  On these axes the first-order term log A / g is a line of slope 1.
  """
  rows = res["rows"]
  g = np.array([r["g"] for r in rows])
  x = 1 / g
  fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=(
      "e-SR Delay by Change Time",
      "Worst-Case Delay Relative to log A / g"))

  def bound_lines(scale: np.ndarray, col: int, legend: bool) -> None:
    for key, name, dash, color in (
        ("lecture_bound", "Lecture 9 Bound", "solid", INK),
        ("info_clock_bound", "Bound of Theorem 9", "dash", INK2),
        ("first_order", "First-Order Term log A/g", "dot", INK2)):
      fig.add_scatter(x=x, y=np.array([r[key] for r in rows]) * scale,
                      mode="lines", name=name, showlegend=legend,
                      line={"color": color, "dash": dash, "width": 2.5},
                      row=1, col=col)

  bound_lines(np.ones_like(g), 1, True)
  for nu, color in zip(res["nus"], RAMP):
    m = np.array([r[f"sr_{nu}"]["mean"] for r in rows])
    e = np.array([r[f"sr_{nu}"]["mcse"] for r in rows])
    fig.add_scatter(x=x, y=m, error_y={"type": "data", "array": 2 * e,
                                       "color": color, "thickness": 1.5},
                    mode="lines+markers", name=f"e-SR, Change Time {nu}",
                    line={"color": color, "width": 2}, marker={"size": 8},
                    row=1, col=1)
  scale = g / np.log(A)
  bound_lines(scale, 2, False)
  for rule, name, color, symbol in (("sr", "e-SR, Worst Case", "#111c4e",
                                     "diamond"),
                                    ("cusum", "e-CUSUM, Worst Case", ORANGE,
                                     "square")):
    m = np.array([r[f"{rule}_sup"]["mean"] for r in rows])
    e = np.array([r[f"{rule}_sup"]["mcse"] for r in rows])
    fig.add_scatter(x=x, y=m * scale, error_y={"type": "data",
                                               "array": 2 * e * scale,
                                               "color": color},
                    mode="lines+markers", name=name,
                    line={"color": color, "width": 2},
                    marker={"size": 9, "symbol": symbol}, row=1, col=2)
  for col in (1, 2):
    fig.update_xaxes(type="log", dtick=1,
                     title_text="1 / KL(Q‖P), Tokens Per Nat",
                     gridcolor=GRID, linecolor=INK2, row=1, col=col)
  fig.update_yaxes(type="log", title_text="Tokens After the Change",
                   gridcolor=GRID, linecolor=INK2, dtick=1, row=1, col=1)
  fig.update_yaxes(title_text="Delay × g / log A", gridcolor=GRID,
                   linecolor=INK2, rangemode="tozero", row=1, col=2)
  fig.update_layout(
      width=1000, height=540, template="plotly_white",
      font={"family": "Helvetica, Arial, sans-serif", "size": 24, "color": INK},
      margin={"l": 70, "r": 20, "t": 40, "b": 20},
      legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.24,
              "yanchor": "top", "font": {"size": 22},
              "entrywidth": 330})
  fig.update_annotations(font={"size": 24})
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
