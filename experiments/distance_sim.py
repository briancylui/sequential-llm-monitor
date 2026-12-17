"""How detection and identification scale with the distance between models.

A controlled Monte Carlo study on a Markov-chain language model, with real
measurements overlaid. The synthetic P is an order-1 Markov chain on V tokens;
Q_eps tilts each row of P by exp(eps * G) for a fixed Gaussian matrix G, so
eps dials the distance continuously. Distances are per-token rates computed
exactly: KL(q || p) under Q's stationary law for detection, KL(p || q) under
P's for identification, and the stationary-average total variation.

Change detection (Q known, e-SR and e-CUSUM, threshold A): delay for a change
at time 0, ARL and P(T <= m) on no-change streams. Identification: Bayes
mixture confidence sequence over {P, Q_eps, S} with S a fixed, farther model;
time until the set is {P} and coverage.

Real points come from the saved traces (nanoGPT, SmolLM2, GPT-2 and the
SmolLM2 / GPT-2 temperature and quantization variants), the identification
variant study and the API logs. No new inference.

Writes results/final/distance.json and results/figures/distance.pdf.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))
import analyze_api  # pylint: disable=g-import-not-at-top,wrong-import-position
import final_mc  # pylint: disable=g-import-not-at-top,wrong-import-position

OUT = Path("results/final")
FIG = Path("results/figures/distance.pdf")
V = 16
A = 1000.0
M_HORIZON = 200
ALPHA = 0.05
RUNS = 1000
NULL_CAP = 20000
TARGET_KL = np.geomspace(0.005, 1.0, 9)
BLUE, ORANGE, AQUA, INK, INK2, GRID, RED = (
    "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6",
    "#ec4647")


# Synthetic models.
def chain(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Returns P, and the tilt matrices for Q and for the far candidate S."""
  rng = np.random.default_rng(seed)
  p = rng.dirichlet(np.full(V, 0.5), size=V)
  return p, rng.standard_normal((V, V)), rng.standard_normal((V, V))


def tilt(p: np.ndarray, g: np.ndarray, eps: float) -> np.ndarray:
  w = p * np.exp(eps * g)
  return w / w.sum(1, keepdims=True)


def stationary(m: np.ndarray) -> np.ndarray:
  vals, vecs = np.linalg.eig(m.T)
  v = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
  return v / v.sum()


def kl_rate(a: np.ndarray, b: np.ndarray) -> float:
  """Per-token KL(a || b) under a's stationary law."""
  return float(stationary(a) @ (a * np.log(a / b)).sum(1))


def tv_rate(a: np.ndarray, b: np.ndarray) -> float:
  return float(stationary(a) @ (0.5 * np.abs(a - b).sum(1)))


def eps_for(p: np.ndarray, g: np.ndarray, target: float, rev: bool) -> float:
  """Bisection for the tilt giving a target KL rate."""
  lo, hi = 0.0, 20.0
  for _ in range(60):
    mid = (lo + hi) / 2
    q = tilt(p, g, mid)
    kl = kl_rate(p, q) if rev else kl_rate(q, p)
    lo, hi = (mid, hi) if kl < target else (lo, mid)
  return (lo + hi) / 2


def sample_logs(src: np.ndarray, models: list[np.ndarray], n: int,
                length: int, rng: np.random.Generator) -> list[np.ndarray]:
  """Samples n streams from ``src``; returns per-token logs under each model."""
  cum = np.cumsum(src, 1)
  state = rng.choice(V, size=n, p=stationary(src))
  logs = [np.empty((n, length)) for _ in models]
  for t in range(length):
    nxt = (rng.random(n)[:, None] > cum[state]).sum(1)
    nxt = np.minimum(nxt, V - 1)
    for k, m in enumerate(models):
      logs[k][:, t] = np.log(m[state, nxt])
    state = nxt
  return logs


def first_alarm(log_lr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """First crossing of A by e-SR and e-CUSUM (inf if none)."""
  n, length = log_lr.shape
  m = np.zeros(n)
  w = np.ones(n)
  t_sr = np.full(n, np.inf)
  t_cu = np.full(n, np.inf)
  e = np.exp(np.minimum(log_lr, 50.0))
  for t in range(length):
    m = e[:, t] * (m + 1)
    w = e[:, t] * np.maximum(w, 1)
    t_sr = np.where(np.isinf(t_sr) & (m >= A), t + 1, t_sr)
    t_cu = np.where(np.isinf(t_cu) & (w >= A), t + 1, t_cu)
  return t_sr, t_cu


def summarize_time(t: np.ndarray, cap: int) -> dict:
  hit = np.isfinite(t)
  return {**final_mc.mean_se(np.minimum(t, cap)),
          "detected": float(hit.mean())}


def synthetic() -> dict:
  p, g, g_s = chain()
  rng = np.random.default_rng(1)
  s_far = tilt(p, g_s, eps_for(p, g_s, 5.0, rev=True))
  det, ident = [], []
  for target in TARGET_KL:
    # Change detection: distance KL(q || p).
    q = tilt(p, g, eps_for(p, g, target, rev=False))
    length = int(min(NULL_CAP, 8 * np.log(A) / target + 200))
    lq, lp = sample_logs(q, [q, p], RUNS, length, rng)
    d_sr, d_cu = first_alarm(lq - lp)
    nq, np_ = sample_logs(p, [q, p], RUNS, NULL_CAP, rng)
    n_sr, n_cu = first_alarm(nq - np_)
    det.append({
        "kl_qp": kl_rate(q, p), "tv": tv_rate(q, p),
        "delay_sr": summarize_time(d_sr, length),
        "delay_cu": summarize_time(d_cu, length),
        "arl_sr": summarize_time(n_sr, NULL_CAP),
        "arl_cu": summarize_time(n_cu, NULL_CAP),
        "fa_sr": final_mc.prop_se(n_sr <= M_HORIZON),
        "fa_cu": final_mc.prop_se(n_cu <= M_HORIZON)})
    # Identification: truth P, wrong candidates Q (distance KL(p || q)), S.
    q2 = tilt(p, g, eps_for(p, g, target, rev=True))
    length = int(min(NULL_CAP, 8 * np.log(2 / ALPHA) / target + 200))
    logs = sample_logs(p, [p, q2, s_far], RUNS, length, rng)
    cum = [np.cumsum(x, 1) for x in logs]
    alive = []
    for j in range(3):
      oth = [cum[i] for i in range(3) if i != j]
      log_m = np.logaddexp(*oth) - np.log(2) - cum[j]
      alive.append(np.maximum.accumulate(log_m, 1) < np.log(1 / ALPHA))
    alive = np.stack(alive)
    single = alive[0] & (alive.sum(0) == 1)
    first = np.where(single.any(1), single.argmax(1) + 1, np.inf)
    ident.append({"kl_pq": kl_rate(p, q2), "tv": tv_rate(p, q2),
                  "time": summarize_time(first, length),
                  "coverage": final_mc.prop_se(alive[0].all(1))})
    print(f"KL {target:.3f}: delay {det[-1]['delay_sr']['mean']:.0f}, "
          f"ARL {det[-1]['arl_sr']['mean']:.0f}, "
          f"FA {det[-1]['fa_sr']['p']:.3f}, "
          f"ident {ident[-1]['time']['mean']:.0f}", flush=True)
  return {"detection": det, "identification": ident}


# Real measurements.
REAL_DET = (("nano_alt", "nanoGPT"), ("smol_alt", "SmolLM2"),
            ("gpt2_alt", "GPT-2"), ("smol_b8", "SmolLM2 8-bit"),
            ("gpt2_b8", "GPT-2 8-bit"), ("smol_tau0.85", "SmolLM2 tau 0.85"),
            ("smol_tau0.7", "SmolLM2 tau 0.7"), ("smol_b4", "SmolLM2 4-bit"))


def real_points() -> dict:
  """Delay, null false alarms and identification on real traces."""
  traces = Path("data/traces")
  det = []
  for stem, label in REAL_DET:
    pair, run = stem.split("_", 1)
    if (traces / f"{stem}.npz").exists() and run in ("alt",):
      z = final_mc.load(pair, run)
    else:
      z = dict(np.load(traces / f"{stem}.npz", allow_pickle=True))
    lr = z["logq"] - z["logp"]
    t_sr, _ = first_alarm(lr)
    det.append({"label": label, "kl_qp": float(z["kl_qp"].mean()),
                "tv": float(z["tv"].mean()),
                "delay": summarize_time(t_sr, lr.shape[1]),
                "runs": int(lr.shape[0])})
  fa = []
  for pair, label in (("nano", "nanoGPT"), ("smol", "SmolLM2"),
                      ("gpt2", "GPT-2")):
    z = final_mc.load(pair, "null")
    alt = final_mc.load(pair, "alt")
    t_sr, _ = first_alarm(z["logq"] - z["logp"])
    fa.append({"label": label, "kl_qp": float(alt["kl_qp"].mean()),
               "fa": final_mc.prop_se(t_sr <= M_HORIZON)})
  # Identification: distance from the truth P to the nearest wrong model,
  # estimated by the mean log-likelihood ratio on streams from P.
  var = json.loads((OUT / "ident_variants.json").read_text())
  ident = []
  for pair, label in (("nano", "nanoGPT"), ("smol", "SmolLM2"),
                      ("gpt2", "GPT-2")):
    z = final_mc.load(pair, "null")
    kl = min(float((z["logp"] - z["logq"]).mean()),
             float((z["logp"] - z["logs"]).mean()))
    r = var[f"{pair}_null"]["Bayes mixture"]
    ident.append({"label": label, "kl_pq": kl, "tv": float(z["tv"].mean()),
                  "time": r["time"], "coverage": r["coverage"]})
  data = analyze_api.prepare()
  names = list(analyze_api.MODELS)
  short = {"gpt-4o (08-06)": "4o 08-06", "gpt-4o (11-20)": "4o 11-20",
           "gpt-4o-mini": "4o-mini", "Llama-3.1-8B": "Llama 8B"}
  for m in names:
    best = None
    for o in names:
      if o == m:
        continue
      kls, tvs = [], []
      for k in range(analyze_api.N_CANARY):
        own = analyze_api.bucket_probs(data[m][k]["ref"])
        oth = analyze_api.bucket_probs(data[m][k]["ref"], data[o][k]["ref"])
        kls.append(sum(v * np.log(v / max(oth[b], 1e-12))
                       for b, v in own.items()))
        tvs.append(analyze_api.tv(own, oth))
      cand = (float(np.mean(kls)), float(np.mean(tvs)))
      best = cand if best is None or cand[0] < best[0] else best
    r = var[f"api_{m}"]["Bayes mixture"]
    ident.append({"label": f"API {short[m]}", "kl_pq": best[0], "tv": best[1],
                  "time": r["time"], "coverage": r["coverage"]})
  return {"detection": det, "false_alarm": fa, "identification": ident}


def figure(syn: dict, real: dict) -> None:
  """Cost and guarantees against difficulty, one column per problem.

  Every distance is an information rate KL(source || rival): tokens come
  from the source and build evidence against the rival. Change detection:
  source Q, rival P. Identification: source the served P, rival its nearest
  wrong candidate. The x-axis is the difficulty 1 / rate (tokens per nat), so
  the first-order cost budget / rate is a line of slope 1 on log-log axes.
  """
  fig = make_subplots(
      rows=2, cols=2, horizontal_spacing=0.1, vertical_spacing=0.17,
      subplot_titles=("Time to identification (tokens)",
                      "Detection delay (tokens)",
                      "Coverage (guarantee ≥ 1 − α)",
                      "ARL ÷ A (guarantee ≥ 1)"))
  # Shared style with the summary figures: dashed navy guarantee, green
  # region where it holds, red where it fails; black diamonds for real models.
  bound = dict(color="#1F3A93", width=3, dash="dash")
  for r, c, lo, mid, hi in ((2, 2, 0.5, 1.0, 40.0),
                            (2, 1, 0.85, 1 - ALPHA, 1.01)):
    fig.add_hrect(y0=mid, y1=hi, fillcolor="rgba(26,127,60,0.10)",
                  line_width=0, row=r, col=c,
                  exclude_empty_subplots=False)
    fig.add_hrect(y0=lo, y1=mid, fillcolor="rgba(192,57,43,0.10)",
                  line_width=0, row=r, col=c,
                  exclude_empty_subplots=False)
  det, idn = syn["detection"], syn["identification"]
  xd = 1 / np.array([d["kl_qp"] for d in det])
  xi = 1 / np.array([d["kl_pq"] for d in idn])
  diamond = dict(color=INK, size=12, symbol="diamond",
                 line=dict(color="white", width=1.5))

  def line(x, rows, key, sub, name, col, dash, r, c, legend, scale=1.0):
    y = np.array([row[key][sub] for row in rows]) * scale
    se = np.array([row[key]["se"] for row in rows]) * scale
    fig.add_scatter(x=x, y=y, mode="lines+markers", name=name,
                    error_y=dict(type="data", array=2 * se, width=0,
                                 thickness=1.5),
                    line=dict(color=col, width=2.5, dash=dash),
                    marker=dict(size=7), showlegend=legend, row=r, col=c)

  # Detection cost. The 67-model API pairs go underneath, as faint dots.
  many = OUT / "delay_many.json"
  if many.exists():
    rows = [r for r in json.loads(many.read_text())["rows"]
            if r["g"] > 0 and r["sr"]["censored"] == 0]
    fig.add_scatter(x=[1 / r["kl"] for r in rows],
                    y=[r["sr"]["mean"] for r in rows], mode="markers",
                    name="67 API models (pairs), e-SR",
                    marker=dict(color="#9aa5b1", size=4, opacity=0.35),
                    row=1, col=2)
  grid = np.geomspace(0.05, 1.2 * xd.max(), 50)
  fig.add_scatter(x=grid, y=np.log(A) * grid, mode="lines",
                  name="Budget × difficulty (first order)",
                  line=dict(color=INK2, width=2, dash="dot"), row=1, col=2)
  line(xd, det, "delay_sr", "mean", "Simulation, e-SR", BLUE, "solid", 1, 2,
       True)
  line(xd, det, "delay_cu", "mean", "Simulation, e-CUSUM", ORANGE, "dot",
       1, 2, True)
  rd = real["detection"]
  fig.add_scatter(x=[1 / d["kl_qp"] for d in rd],
                  y=[d["delay"]["mean"] for d in rd], mode="markers",
                  name="Real models", marker=diamond, row=1, col=2)
  # Identification cost.
  g2 = np.geomspace(0.05, 1.2 * xi.max(), 50)
  fig.add_scatter(x=g2, y=np.log(2 / ALPHA) * g2, mode="lines",
                  showlegend=False, line=dict(color=INK2, width=2, dash="dot"),
                  row=1, col=1)
  line(xi, idn, "time", "mean", "", BLUE, "solid", 1, 1, False)
  ri = real["identification"]
  fig.add_scatter(x=[1 / d["kl_pq"] for d in ri],
                  y=[d["time"]["mean"] for d in ri], mode="markers",
                  showlegend=False, marker=diamond, row=1, col=1)
  # Guarantees, higher is better.
  line(xd, det, "arl_sr", "mean", "", BLUE, "solid", 2, 2, False, 1 / A)
  line(xd, det, "arl_cu", "mean", "", ORANGE, "dot", 2, 2, False, 1 / A)
  fig.add_scatter(x=[0.05, 400], y=[1, 1], mode="lines", name="Guarantee",
                  line=bound, row=2, col=2)
  line(xi, idn, "coverage", "p", "", BLUE, "solid", 2, 1, False)
  fig.add_scatter(x=[1 / d["kl_pq"] for d in ri],
                  y=[d["coverage"]["p"] for d in ri], mode="markers",
                  showlegend=False, marker=diamond, row=2, col=1)
  fig.add_hline(y=1 - ALPHA, line=bound, row=2, col=1)
  titles = {1: "1 / KL(P‖Q) (tokens/nat)",
            2: "1 / KL(Q‖P) (tokens/nat)"}
  for r in (1, 2):
    for c in (1, 2):
      fig.update_xaxes(type="log", dtick=1, gridcolor=GRID, linecolor=INK2,
                       range=[np.log10(0.05), np.log10(400)],
                       title_text=titles[c] if r == 2 else None,
                       row=r, col=c)
  for r, c in ((1, 1), (1, 2), (2, 2)):
    fig.update_yaxes(type="log", dtick=1, gridcolor=GRID, linecolor=INK2,
                     row=r, col=c)
  fig.update_yaxes(range=[np.log10(0.5), np.log10(40)], row=2, col=2)
  fig.update_yaxes(range=[0.85, 1.01],
                   gridcolor=GRID, linecolor=INK2, row=2, col=1)
  fig.update_layout(width=800, height=620, template="plotly_white",
                    font=dict(family="Helvetica, Arial, sans-serif", size=24,
                              color=INK),
                    margin=dict(l=20, r=15, t=40, b=20),
                    legend=dict(orientation="h", x=0.5, xanchor="center",
                                y=-0.2, yanchor="top", font=dict(size=20),
                                entrywidthmode="fraction", entrywidth=0.5,
                                itemsizing="constant"))
  fig.update_annotations(font=dict(size=23))
  # Row labels: the top row is the cost of a missed or late decision (power,
  # Type II error); the bottom row is the false-alarm guarantee (Type I).
  for text, y in (("<b>Cost, power</b><br>Type II error", 0.80),
                  ("<b>False alarms</b><br>Type I error", 0.20)):
    fig.add_annotation(text=text, xref="paper", yref="paper", x=-0.155, y=y,
                       xanchor="center", yanchor="middle", textangle=-90,
                       showarrow=False, align="center",
                       font=dict(size=21, color=INK))
  # Column headers: identification on the left, change detection on the right.
  for text, x in (("<b>Model identification</b>", 0.225),
                  ("<b>Change detection</b>", 0.775)):
    fig.add_annotation(text=text, xref="paper", yref="paper", x=x, y=1.075,
                       xanchor="center", yanchor="bottom", showarrow=False,
                       font=dict(size=25, color=INK))
  fig.update_layout(width=870, height=670,
                    margin=dict(l=150, r=15, t=95, b=20))
  fig.write_image(FIG)


def main() -> None:
  path = OUT / "distance.json"
  if "--plot" in sys.argv and path.exists():
    res = json.loads(path.read_text())
  else:
    res = {"synthetic": synthetic(), "real": real_points()}
    path.write_text(json.dumps(res, indent=1))
  figure(res["synthetic"], res["real"])
  for d in res["real"]["detection"]:
    print(d["label"], round(d["kl_qp"], 3), d["delay"])
  for d in res["real"]["identification"]:
    print(d["label"], round(d["kl_pq"], 3), round(d["tv"], 3),
          d["time"]["mean"] if d["time"] else None, d["coverage"]["p"])


if __name__ == "__main__":
  main()
