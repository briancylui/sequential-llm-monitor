"""Core experiments of the final report, replayed on saved teacher-forced traces.

Inference only: reads data/traces/*.npz (written by experiments/collect.py)
and results/train_nanogpt.log, and writes results/final/core.json and
figures under results/final/figures/.

Sections:
  1. Validation loss of the nanoGPT checkpoints (why 2000 iterations is P).
  2. Growth rate per token of each e-factor under Q (the power ordering).
  3. SR against CUSUM at a fixed guarantee and at matched realized alarms.
  4. Identification: a confidence set over candidate checkpoints.
  5. Identify, then detect: the reference P is unknown among candidates.
  6. A human-reader excerpt with a hidden switch (SmolLM2).

Usage: python experiments/final_theory.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modelwatch import detectors

TRACES = Path("data/traces")
OUT = Path("results/final")
FIG = OUT / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
VIOLET, RED = "#6a4ce2", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FONT = dict(family="Helvetica, Arial, sans-serif", size=22, color=INK)
PAIRS = ("nano", "smol", "gpt2")
PAIR_NAMES = {"nano": "nanoGPT", "smol": "SmolLM2", "gpt2": "GPT-2"}
TILT_KEYS = ("tilt-0.5", "tilt-0.25", "tilt-0.1", "tilt0.1", "tilt0.25",
             "tilt0.5")
ALPHA = 0.05
NUMBERS: dict = {}


def load(name: str) -> dict:
  z = np.load(TRACES / f"{name}.npz", allow_pickle=True)
  return {k: z[k] for k in z.files}


def style(fig: go.Figure, width: int, height: int, top: int = 70,
          bottom: int = 70) -> go.Figure:
  """Shared layout: white surface, recessive grid, legend on top."""
  fig.update_layout(template="plotly_white", font=FONT, width=width,
                    height=height,
                    margin=dict(l=80, r=30, t=top, b=bottom),
                    legend=dict(orientation="h", y=1.02, yanchor="bottom",
                                x=0, xanchor="left"))
  fig.update_xaxes(gridcolor=GRID, linecolor=INK2, zeroline=False)
  fig.update_yaxes(gridcolor=GRID, linecolor=INK2, zeroline=False)
  fig.update_annotations(font=dict(size=22, color=INK))
  fig.update_layout(legend=dict(font=dict(size=21)))
  return fig


def save(fig: go.Figure, name: str) -> None:
  FIG.mkdir(parents=True, exist_ok=True)
  fig.write_image(FIG / f"{name}.pdf")
  fig.write_image(FIG / f"{name}.png", scale=2)


def factors(z: dict) -> dict:
  """Log e-factors per variant; the tilt variant is a grid of bets."""
  out = {"Q Known": z["logq"] - z["logp"]}
  for k in (20, 5, 1):
    out[f"Q Known, Top-{k}"] = z[f"q_k{k}"]
  out["Surrogate"] = z["logs"] - z["logp"]
  out["Surrogate, Top-20"] = z["s_k20"]
  out["Model-Free Tilt"] = np.stack([z[k] for k in TILT_KEYS])
  return out


def paths(lf: np.ndarray, kind: str) -> np.ndarray:
  """Log SR or CUSUM path; a grid is mixed with uniform weights."""
  if lf.ndim == 3:
    if kind == "SR":
      return detectors.mixture_sr_path(lf)
    # The average of CUSUM detectors is itself a valid e-detector.
    stacked = np.stack([detectors.cusum_path(x) for x in lf])
    m = stacked.max(0)
    return m + np.log(np.exp(stacked - m).mean(0))
  return detectors.sr_path(lf) if kind == "SR" else detectors.cusum_path(lf)


def nu_of(z: dict) -> np.ndarray:
  return (z["src"] == 0).sum(1)


# 1. Validation loss.

def ramp(v: float, lo: float, hi: float) -> str:
  """Sequential blue: light for small values, dark for large ones."""
  a = np.array([0xcf, 0xe1, 0xf7]) / 255
  b = np.array([0x0b, 0x3d, 0x91]) / 255
  w = float(np.clip((v - lo) / (hi - lo), 0, 1)) if hi > lo else 1.0
  r, g, bl = (255 * (a + w * (b - a))).round().astype(int)
  return f"#{r:02x}{g:02x}{bl:02x}"

CKPT = {"S (500)": ramp(500, 0, 2000), "Q (1000)": ramp(1000, 0, 2000),
        "P (2000)": ramp(2000, 0, 2000)}

def fig_val_loss() -> None:
  rows = []
  for line in Path("results/train_nanogpt.log").read_text().splitlines():
    m = re.match(r"iter (\d+) train ([\d.]+) val ([\d.]+)", line)
    if m:
      rows.append(tuple(float(x) for x in m.groups()))
  it, tr, va = map(np.array, zip(*rows))
  NUMBERS["val_loss"] = {int(i): float(v) for i, v in zip(it, va)}
  fig = go.Figure()
  fig.add_scatter(x=it, y=tr, name="Train", mode="lines+markers",
                  line=dict(color=INK2, width=2, dash="dot"),
                  marker=dict(size=9))
  fig.add_scatter(x=it, y=va, name="Validation", mode="lines+markers",
                  line=dict(color=BLUE, width=2), marker=dict(size=9))
  roles = {500: "S", 1000: "Q", 2000: "P", 4000: "Overfit"}
  for i, v in zip(it, va):
    if int(i) in roles:
      fig.add_annotation(x=np.log10(i), y=v, text=roles[int(i)],
                         showarrow=False, yshift=30,
                         font=dict(size=26, color=ramp(min(i, 2000), 0, 2000)
                                   if int(i) <= 2000 else INK))
  fig.update_xaxes(type="log", title_text="Training Iterations",
                   tickvals=[250, 500, 1000, 2000, 4000])
  fig.update_yaxes(title_text="Nats Per Character",
                   range=[0.95, 2.4])
  style(fig, 470, 430)
  fig.update_layout(font=dict(size=24), legend=dict(font=dict(size=24)),
                    margin=dict(l=75, r=15))
  fig.update_annotations(font=dict(size=22))
  save(fig, "val_loss")


# 2. Growth rate per token under Q, and the information each factor needs.
def growth_rates() -> dict:
  """Mean log-factor per token on streams from Q (change at token 0)."""
  res = {}
  for pair in PAIRS:
    z = load(f"{pair}_alt")
    row = {}
    for name, lf in factors(z).items():
      if lf.ndim == 3:
        best = max(float(x.mean()) for x in lf)
        row[name] = best
      else:
        row[name] = float(lf.mean())
    row["KL(q||p)"] = float(z["kl_qp"].mean())
    res[pair] = row
  NUMBERS["growth"] = res
  return res


# 3. SR against CUSUM.
def sr_vs_cusum() -> dict:
  """Delay and early alarms on change streams; matched calibration on nano."""
  res = {}
  cs = (100, 1000, 10_000)
  for pair in PAIRS:
    z = load(f"{pair}_chg")
    null = load(f"{pair}_null")
    nu = nu_of(z)
    pr = {}
    for name in ("Q Known", "Surrogate", "Model-Free Tilt"):
      lf_c, lf_n = factors(z)[name], factors(null)[name]
      for kind in ("SR", "CUSUM"):
        pc, pn = paths(lf_c, kind), paths(lf_n, kind)
        r = {}
        for c in cs:
          t = detectors.first_crossing(pc, c)
          tn = detectors.first_crossing(pn, c)
          after = t > nu
          d = (t - nu)[after]
          r[str(c)] = {
              "early": float(np.mean(~after)),
              "null_false_by_nu": float(np.mean(tn <= nu.min())),
              "bound_by_nu": float(nu.min() / c),
              "median_delay": float(np.median(d)) if d.size else None,
              "detected": float(np.isfinite(d).mean()) if d.size else 0.0}
        pr[f"{name} {kind}"] = r
    res[pair] = pr
  # Matched realized false alarm on nanoGPT (256 null streams of 3000).
  z, null = load("nano_chg"), load("nano_null")
  nu = int(nu_of(z).min())
  m = nu
  matched = {}
  for name in ("Q Known", "Surrogate", "Model-Free Tilt"):
    for kind in ("SR", "CUSUM"):
      pn = paths(factors(null)[name], kind)[:, :m]
      pc = paths(factors(z)[name], kind)
      # Smallest threshold with at most 5% of null streams alarming by m.
      peak = np.sort(pn.max(1))
      log_c = peak[int(np.ceil(0.95 * len(peak))) - 1] + 1e-9
      t = detectors.first_crossing(pc, np.exp(log_c))
      d = (t - nu)[t > nu]
      matched[f"{name} {kind}"] = {"log_c": float(log_c),
                                   "median_delay": float(np.median(d)),
                                   "early": float(np.mean(t <= nu))}
  res["matched_nano"] = matched
  NUMBERS["sr_vs_cusum"] = res
  return res


def fig_power(res: dict) -> None:
  """Delay against the guarantee for SR and CUSUM, three factors (nanoGPT)."""
  fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.14,
                      subplot_titles=("Median Delay After The Switch",
                                      "False Alarms Before The Switch"))
  z, null = load("nano_chg"), load("nano_null")
  nu = nu_of(z)
  cs = np.logspace(1, 5, 9)
  colors = {"Q Known": BLUE, "Surrogate": ORANGE, "Model-Free Tilt": AQUA}
  for name, col in colors.items():
    for kind, dash in (("SR", "solid"), ("CUSUM", "dash")):
      pc = paths(factors(z)[name], kind)
      pn = paths(factors(null)[name], kind)[:, : int(nu.min())]
      med, fa = [], []
      for c in cs:
        t = detectors.first_crossing(pc, c)
        d = (t - nu)[t > nu]
        med.append(np.median(d) if d.size else np.nan)
        fa.append(np.mean(detectors.first_crossing(pn, c) < np.inf))
      label = f"{name}, e-{kind}"
      fig.add_scatter(x=cs, y=med, mode="lines+markers", name=label,
                      line=dict(color=col, dash=dash, width=2),
                      marker=dict(size=8), row=1, col=1)
      fig.add_scatter(x=cs, y=fa, mode="lines+markers", name=label,
                      showlegend=False,
                      line=dict(color=col, dash=dash, width=2),
                      marker=dict(size=8), row=1, col=2)
  fig.add_scatter(x=cs, y=np.minimum(1, nu.min() / cs), mode="lines",
                  name="Bound m / A", line=dict(color=INK, width=2,
                                                 dash="dot"), row=1, col=2)
  fig.update_xaxes(type="log", title_text="Threshold A", dtick=1,
                   exponentformat="power")
  fig.update_yaxes(title_text="Characters", type="log",
                   tickvals=[10, 20, 50, 100, 200], row=1, col=1)
  fig.update_yaxes(title_text="Share With T ≤ 600", row=1, col=2,
                   range=[0, 1.02])
  style(fig, 900, 540, top=60)
  fig.update_layout(margin=dict(b=200),
                    legend=dict(y=-0.2, yanchor="top", x=0.5,
                                xanchor="center"))
  save(fig, "power")


# 4-5. Identification and identify-then-detect.
def confidence_set(z: dict, alpha: float = ALPHA) -> np.ndarray:
  """Alive indicator (3, n, T) of {P, Q, S} in the running intersection."""
  cum = np.stack([np.cumsum(z[k], 1) for k in ("logp", "logq", "logs")])
  alive = []
  for j in range(3):
    others = [cum[i] for i in range(3) if i != j]
    log_m = np.logaddexp(*others) - np.log(2) - cum[j]
    alive.append(np.maximum.accumulate(log_m, 1) < np.log(1 / alpha))
  return np.stack(alive)


def identification() -> dict:
  res = {}
  for pair in PAIRS:
    for run, truth in (("null", 0), ("alt", 1)):
      z = load(f"{pair}_{run}")
      alive = confidence_set(z)
      single = alive[truth] & (alive.sum(0) == 1)
      first = np.where(single.any(1), single.argmax(1) + 1, np.inf)
      res[f"{pair}_{run}"] = {
          "coverage": float(alive[truth].all(1).mean()),
          "median_to_singleton": float(np.median(first)),
          "q90_to_singleton": float(np.quantile(first, 0.9)),
          "identified": float(np.isfinite(first).mean()),
          "streams": int(len(first))}
  NUMBERS["identification"] = res
  return res


def identify_then_detect(z: dict, alpha: float = ALPHA) -> tuple[np.ndarray,
                                                                 np.ndarray]:
  """Log factors and forced-alarm times when P is unknown in {P, Q, S}.

  The denominator is the largest probability among candidates still in the
  confidence set C_{t-1}; the numerator mixes the candidates outside it. If
  C_{t-1} is empty, the detector alarms.
  """
  logs = np.stack([z["logp"], z["logq"], z["logs"]])
  alive = confidence_set(z, alpha)
  prev = np.concatenate([np.ones_like(alive[:, :, :1]), alive[:, :, :-1]], 2)
  den = np.where(prev, logs, -np.inf).max(0)
  out_n = (~prev).sum(0)
  num_sum = np.where(~prev, logs, -np.inf)
  m = num_sum.max(0)
  num = np.where(out_n > 0, m + np.log(np.exp(num_sum - np.where(
      np.isfinite(m), m, 0)).sum(0) + 1e-300) - np.log(np.maximum(out_n, 1)),
                 0.0)
  lf = np.where(out_n > 0, num - den, 0.0)
  lf = np.where(np.isfinite(den), lf, 0.0)
  empty = ~prev.any(0)
  t_empty = np.where(empty.any(1), empty.argmax(1) + 1, np.inf)
  return lf, t_empty


def unify() -> dict:
  """Identify-then-detect against the oracle on all three pairs."""
  res = {}
  c = 10_000
  for pair in PAIRS:
    z, null = load(f"{pair}_chg"), load(f"{pair}_null")
    nu = nu_of(z)
    r = {}
    lf, te = identify_then_detect(z)
    t = np.minimum(detectors.first_crossing(detectors.sr_path(lf), c), te)
    lfn, ten = identify_then_detect(null)
    tn = np.minimum(detectors.first_crossing(detectors.sr_path(lfn), c), ten)
    alive = confidence_set(z)
    single = alive[0] & (alive.sum(0) == 1)
    t_id = np.where(single.any(1), single.argmax(1) + 1, np.inf)
    oracle = detectors.first_crossing(
        detectors.sr_path(z["logq"] - z["logp"]), c)
    mix = np.logaddexp(z["logq"], z["logs"]) - np.log(2) - z["logp"]
    p_known = detectors.first_crossing(detectors.sr_path(mix), c)
    m = int(nu.min())
    for name, tt in (("Oracle (P, Q Known)", oracle),
                     ("P Known, Q In {Q, S}", p_known),
                     ("P Unknown In {P, Q, S}", t)):
      d = (tt - nu)[tt > nu]
      r[name] = {"median_delay": float(np.median(d)),
                 "early": float(np.mean(tt <= nu)),
                 "detected": float(np.isfinite(d).mean())}
    r["null_false_by_m"] = float(np.mean(tn <= m))
    r["bound"] = ALPHA + m / c
    r["m"] = m
    r["median_identification"] = float(np.median(t_id))
    r["identified_before_switch"] = float(np.mean(t_id <= nu))
    res[pair] = r
  NUMBERS["unify"] = res
  return res


def fig_identify() -> None:
  """Confidence-set size over time, and evidence against each candidate."""
  z = load("nano_chg")
  nu = int(nu_of(z).min())
  alive = confidence_set(z)
  fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13,
                      subplot_titles=("Candidates Still In The Set",
                                      "Evidence Against Each Candidate"))
  t = np.arange(1, alive.shape[2] + 1)
  for j, (name, col) in enumerate((("P (2000)", CKPT["P (2000)"]),
                                   ("Q (1000)", CKPT["Q (1000)"]),
                                   ("S (500)", CKPT["S (500)"]))):
    fig.add_scatter(x=t, y=alive[j].mean(0), name=name,
                    line=dict(color=col, width=2.5), row=1, col=1)
  cum = np.stack([np.cumsum(z[k], 1) for k in ("logp", "logq", "logs")])
  for j, (name, col) in enumerate((("P (2000)", CKPT["P (2000)"]),
                                   ("Q (1000)", CKPT["Q (1000)"]),
                                   ("S (500)", CKPT["S (500)"]))):
    others = [cum[i] for i in range(3) if i != j]
    log_m = np.logaddexp(*others) - np.log(2) - cum[j]
    fig.add_scatter(x=t, y=np.median(log_m, 0), name=name, showlegend=False,
                    line=dict(color=col, width=2.5), row=1, col=2)
  for col in (1, 2):
    fig.add_vline(x=nu, line=dict(color=INK2, dash="dash", width=1.5),
                  row=1, col=col)
  fig.add_annotation(x=nu, y=0.55, text="Switch", showarrow=False,
                     xshift=-45, row=1, col=1, font=dict(size=22))
  fig.add_hline(y=np.log(1 / ALPHA), line=dict(color=RED, dash="dot",
                                               width=1.5), row=1, col=2)
  fig.add_annotation(x=880, y=np.log(1 / ALPHA), text="log(1/α)",
                     showarrow=False, yshift=-20, row=1, col=2,
                     font=dict(size=22, color=INK))
  fig.update_xaxes(title_text="Characters")
  fig.update_yaxes(title_text="Share Of Streams", range=[0, 1.05], row=1,
                   col=1)
  fig.update_yaxes(title_text="Median log M<sub>t</sub>(θ)", row=1, col=2,
                   range=[-80, 260])
  style(fig, 900, 460, top=120)
  fig.update_layout(legend=dict(y=1.14))
  save(fig, "identify")


# 6. Human-reader excerpt.
def human_excerpt(stream: int = 12) -> dict:
  """Turns of one SmolLM2 change stream, and where detectors alarm."""
  from transformers import AutoTokenizer  # pylint: disable=g-import-not-at-top
  tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
  z = load("smol_chg")
  tokens = z["token"][stream].astype(int)
  turn = z["turn"][stream].astype(int)
  nu = int(nu_of(z)[stream])
  bounds = np.flatnonzero(np.diff(turn) != 0) + 1
  starts = np.concatenate([[0], bounds])
  ends = np.concatenate([bounds, [len(tokens)]])
  turns = [{"start": int(a), "end": int(b),
            "text": tok.decode(tokens[a:b]), "from_q": bool(a >= nu)}
           for a, b in zip(starts, ends)]
  alarms = {}
  for name in ("Q Known", "Surrogate", "Model-Free Tilt"):
    lf = factors({k: v[stream:stream + 1] for k, v in z.items()
                  if k != "domains"})[name]
    t = detectors.first_crossing(paths(lf, "SR"), 1000)[0]
    alarms[name] = None if not np.isfinite(t) else int(t)
  res = {"stream": stream, "nu": nu, "turns": turns, "alarms_c1000": alarms}
  NUMBERS["human"] = res
  return res


# 7. Hero figure: the detectors on the reader-test stream.
def fig_hero(stream: int = 12) -> None:
  """log10 SR statistic of three factors on one SmolLM2 stream with a switch."""
  z = load("smol_chg")
  one = {k: v[stream:stream + 1] for k, v in z.items() if k != "domains"}
  nu = int(nu_of(z)[stream])
  turn = z["turn"][stream].astype(int)
  starts = np.concatenate([[0], np.flatnonzero(np.diff(turn) != 0) + 1])
  t = np.arange(1, turn.size + 1)
  fig = go.Figure()
  top, cap = 17, 11
  for k, a in enumerate(starts):
    fig.add_annotation(x=(a + (list(starts[1:]) + [turn.size])[k]) / 2, y=top - 0.8, text=f"Answer {k + 1}",
                       showarrow=False, font=dict(size=20, color=INK2))
    if k:
      fig.add_vline(x=a, line=dict(color=GRID, width=1.5))
  fig.add_vrect(x0=nu, x1=turn.size, fillcolor="#fbd3d3", opacity=0.35,
                line_width=0, layer="below")
  fig.add_vline(x=nu, line=dict(color=INK2, dash="dash", width=2))
  fig.add_annotation(x=nu, y=top - 2.4, text="Switch To The 135M Model",
                     showarrow=False, xanchor="left", xshift=8,
                     font=dict(size=15, color=INK))
  fig.add_hline(y=3, line=dict(color=RED, width=2))
  fig.add_annotation(x=4, y=3, text="Alarm At A = 1000", showarrow=False,
                     xanchor="left", yshift=14, font=dict(size=15, color=RED))
  names = {"Q Known": ("Cheaper Model Known", BLUE),
           "Surrogate": ("Surrogate (A Different Small Model)", ORANGE),
           "Model-Free Tilt": ("Model-Free (Premium Model Only)", AQUA)}
  for key, (label, col) in names.items():
    path = paths(factors(one)[key], "SR")[0] / np.log(10)
    fig.add_scatter(x=t, y=np.clip(path, -3, cap), mode="lines", name=label,
                    line=dict(color=col, width=2.5))
  fig.update_xaxes(title_text="Served Token", range=[0, turn.size])
  fig.update_yaxes(title_text="log<sub>10</sub> e-SR Statistic",
                   range=[-3, top], tickvals=[0, 3, 6, 9])
  style(fig, 900, 420, top=80)
  fig.update_layout(font=dict(size=22), legend=dict(font=dict(size=21)))
  fig.update_annotations(font=dict(size=21))
  save(fig, "hero")


def main() -> None:
  OUT.mkdir(parents=True, exist_ok=True)
  fig_val_loss()
  growth_rates()
  sr_vs_cusum()
  fig_power(NUMBERS["sr_vs_cusum"])
  identification()
  unify()
  fig_identify()
  human_excerpt()
  fig_hero()
  (OUT / "core.json").write_text(json.dumps(NUMBERS, indent=1))
  slim = {k: v for k, v in NUMBERS.items() if k != "human"}
  print(json.dumps(slim, indent=1)[:12000])
  for tr in NUMBERS["human"]["turns"]:
    print("Q" if tr["from_q"] else "P", tr["start"], repr(tr["text"][:300]))
  print(NUMBERS["human"]["alarms_c1000"], NUMBERS["human"]["nu"])


if __name__ == "__main__":
  main()
