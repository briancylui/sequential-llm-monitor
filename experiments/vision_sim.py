"""Image extension: e-detectors on autoregressive pixel streams (simulation).

Writes results/final/vision.json and results/final/figures/vision.{pdf,png}.
Usage: python experiments/vision_sim.py [--streams 200]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modelwatch import detectors
from modelwatch import vision

OUT = Path("results/final")
N_IMAGES = 4
TILT = (-0.5, -0.25, 0.25, 0.5)
INK, INK2, RED, BLUE = "#191919", "#666666", "#ec4647", "#257de0"


def tilt_log_factors(p1: np.ndarray, pixels: np.ndarray) -> np.ndarray:
  """Model-free tilts of the Bernoulli law p: shape (len(TILT), n, T)."""
  p_x = np.where(pixels == 1, p1, 1.0 - p1)
  out = []
  for beta in TILT:
    norm = p1 ** (1 + beta) + (1 - p1) ** (1 + beta)
    out.append(beta * np.log(p_x) - np.log(norm))
  return np.stack(out)


def first_cross(log_path: np.ndarray, c: float) -> np.ndarray:
  hit = log_path >= np.log(c)
  t = hit.argmax(1).astype(float) + 1
  t[~hit.any(1)] = np.inf
  return t


def run(streams: int) -> dict:
  """Fits the pixel models, simulates streams, and replays the detectors."""
  images, labels = vision.load_mnist()
  models = {"p": vision.PixelModel(vision.P_OFFSETS, "P"),
            "q": vision.PixelModel(vision.Q_OFFSETS, "Q"),
            "s": vision.PixelModel(vision.S_OFFSETS, "S")}
  for m in models.values():
    m.fit(images, labels)
  rng = np.random.default_rng(0)
  side2 = vision.SIDE ** 2
  nu = side2 + side2 // 2
  res = {"nu": nu, "tokens": N_IMAGES * side2}
  runs = {}
  for name, switch in (("null", None), ("change", nu)):
    lab = rng.integers(0, 10, size=(streams, N_IMAGES))
    parts = []
    for k in range(N_IMAGES):
      src = np.zeros((streams, side2), dtype=np.int64)
      if switch is not None:
        start = switch - k * side2
        src[:, max(0, start):] = 1 if start < side2 else 0
      parts.append(vision.sample_and_score(models, src, lab[:, k], seed=k + 10 * (switch is None)))
    runs[name] = {key: np.concatenate([p[key] for p in parts], axis=1)
                  for key in parts[0]}
    runs[name]["labels"] = lab
  thresholds = [100, 1000, 10000]
  res["detectors"] = {}
  for det in ("Q Known", "Surrogate", "Model-Free"):
    res["detectors"][det] = {}
    for kind in ("SR", "CUSUM"):
      row = {}
      for name, z in runs.items():
        if det == "Q Known":
          lf = z["log_q"] - z["log_p"]
        elif det == "Surrogate":
          lf = z["log_s"] - z["log_p"]
        else:
          lf = tilt_log_factors(z["p1_p"], z["pixels"])
        if lf.ndim == 3:
          path = (detectors.mixture_sr_path(lf) if kind == "SR" else
                  np.max(np.stack([detectors.cusum_path(x) for x in lf]), 0)
                  - np.log(len(TILT)))
        else:
          path = (detectors.sr_path(lf) if kind == "SR"
                  else detectors.cusum_path(lf))
        for c in thresholds:
          t = first_cross(path, c)
          if name == "null":
            fa = float(np.mean(t <= res["tokens"]))
            row[f"false_{c}"] = fa
            row[f"false_se_{c}"] = float(np.sqrt(fa * (1 - fa) / t.size))
            row[f"bound_{c}"] = min(1.0, res["tokens"] / c)
          else:
            after = t[t > nu] - nu
            row[f"early_{c}"] = float(np.mean(t <= nu))
            row[f"median_{c}"] = float(np.median(after)) if after.size else None
            row[f"detected_{c}"] = float(np.isfinite(after).mean())
            # Mean delay censored at the end of the stream, with its MCSE.
            cens = np.minimum(after, res["tokens"] - nu)
            row[f"mean_{c}"] = float(cens.mean())
            row[f"se_{c}"] = float(cens.std(ddof=1) / np.sqrt(cens.size))
            row[f"runs_{c}"] = int(cens.size)
        if det == "Q Known" and kind == "SR" and name == "change":
          # Show a run whose delay is the median delay.
          t4 = first_cross(path, 1e4)
          ok = np.flatnonzero(np.isfinite(t4) & (t4 > nu))
          med = np.median(t4[ok])
          # Among runs within 10% of the median delay, show the one with the
          # most ink, so every digit is visible.
          near = ok[np.abs(t4[ok] - med) <= 0.1 * (med - nu)]
          ink = z["pixels"][near].reshape(len(near), N_IMAGES, -1).sum(2).min(1)
          pick = int(near[np.argmax(ink)])
          res["example_index"] = pick
          res["example_path"] = path[pick].tolist()
      res["detectors"][det][kind] = row
  # Information per pixel after the switch, and identification over {P, Q, S}.
  z = runs["change"]
  q1, p1 = z["p1_q"][:, nu:], z["p1_p"][:, nu:]
  kl = q1 * np.log(q1 / p1) + (1 - q1) * np.log((1 - q1) / (1 - p1))
  res["kl_per_pixel"] = float(kl.mean())
  res["kl_per_image"] = float(kl.mean() * side2)
  alpha = 0.05
  ident = {}
  for truth, z in (("P", runs["null"]),):
    cum = {k: np.cumsum(z[f"log_{k}"], axis=1) for k in ("p", "q", "s")}
    alive = {}
    for k in cum:
      others = [cum[j] for j in cum if j != k]
      log_m = np.logaddexp(*others) - np.log(2) - cum[k]
      alive[k] = np.maximum.accumulate(log_m, axis=1) < np.log(1 / alpha)
    single = alive["p"] & ~alive["q"] & ~alive["s"]
    first = np.where(single.any(1), single.argmax(1) + 1, np.inf)
    cov = float(alive["p"].all(1).mean())
    fin = first[np.isfinite(first)]
    ident[truth] = {"coverage": cov,
                    "coverage_se": float(np.sqrt(cov * (1 - cov) / first.size)),
                    "mean_pixels_to_singleton": float(fin.mean()),
                    "se_pixels_to_singleton": float(fin.std(ddof=1)
                                                    / np.sqrt(fin.size)),
                    "median_pixels_to_singleton": float(np.median(first))}
  res["identification"] = ident
  pick = res["example_index"]
  res["example"] = {"pixels": runs["change"]["pixels"][pick].tolist(),
                    "labels": runs["change"]["labels"][pick].tolist()}
  return res


def figure(res: dict) -> None:
  """Images of one stream with the switch, and the SR statistic per pixel."""
  side = vision.SIDE
  side2 = side * side
  pix = np.array(res["example"]["pixels"]).reshape(N_IMAGES, side, side)
  path = np.array(res["example_path"]).reshape(N_IMAGES, side, side)
  alarm = int(np.argmax(np.array(res["example_path"]) >= np.log(1e4)))
  fig = make_subplots(rows=2, cols=N_IMAGES, vertical_spacing=0.1,
                      horizontal_spacing=0.03,
                      subplot_titles=[f"Image {k + 1}" for k in
                                      range(N_IMAGES)] + [""] * N_IMAGES)
  for k in range(N_IMAGES):
    tok = np.arange(k * side2, (k + 1) * side2).reshape(side, side)
    shade = np.where(tok >= res["nu"], 0.35, 0.0)
    img = pix[k] * 1.0 + shade * (1 - pix[k])
    fig.add_heatmap(z=img[::-1], colorscale=[[0, "white"], [0.35, "#fbd3d3"],
                                             [1, INK]],
                    zmin=0, zmax=1, showscale=False, row=1, col=k + 1)
    fig.add_heatmap(z=np.clip(path[k], -2, 12)[::-1], colorscale="Blues",
                    zmin=-2, zmax=12, showscale=k == N_IMAGES - 1,
                    colorbar=dict(title="log M<sub>t</sub>", len=0.45,
                                  y=0.22, thickness=16),
                    row=2, col=k + 1)
    if alarm // side2 == k:
      r, c = divmod(alarm % side2, side)
      for row in (1, 2):
        fig.add_scatter(x=[c], y=[side - 1 - r], mode="markers",
                        marker=dict(symbol="x", size=16, color=RED,
                                    line=dict(width=3)), showlegend=False,
                        row=row, col=k + 1)
  fig.update_xaxes(visible=False)
  fig.update_yaxes(visible=False, scaleanchor="x")
  fig.update_layout(width=900, height=520, template="plotly_white",
                    font=dict(family="Helvetica, Arial, sans-serif", size=28,
                              color=INK),
                    margin=dict(l=20, r=20, t=60, b=20))
  fig.update_annotations(font=dict(size=28))
  for k in range(1, N_IMAGES + 1):
    fig.update_yaxes(scaleanchor=f"x{k if k > 1 else ''}", row=1, col=k)
  fig.write_image(OUT / "figures" / "vision.pdf")
  fig.write_image(OUT / "figures" / "vision.png", scale=2)


def main() -> None:
  """Runs the simulation and writes the numbers and the figure."""
  parser = argparse.ArgumentParser()
  parser.add_argument("--streams", type=int, default=200)
  args = parser.parse_args()
  (OUT / "figures").mkdir(parents=True, exist_ok=True)
  res = run(args.streams)
  figure(res)
  slim = {k: v for k, v in res.items() if k not in ("example",
                                                     "example_path")}
  (OUT / "vision.json").write_text(json.dumps(slim, indent=1))
  print(json.dumps(slim, indent=1))


if __name__ == "__main__":
  main()
