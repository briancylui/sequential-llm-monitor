"""Analysis and Plotly figures for the final report.

Reads data/final/*.npz, data/traces/smol_mix*.npz and (if present) data/api/,
and writes results/final/figures/*.pdf|png and results/final/numbers.json.

Usage:
  python experiments/analyze_final.py [--reps 300] [--only canary,dilution]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modelwatch import conformal
from modelwatch import detectors
from modelwatch import dilution
from modelwatch.fastgen import EPS_GRID

DATA = Path("data/final")
OUT = Path("results/final")
FIG = OUT / "figures"
# Reference categorical palette (light mode) and text inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FONT = dict(family="Helvetica, Arial, sans-serif", size=15, color=INK)
NUMBERS: dict = {}


def style(fig: go.Figure, width: int = 1000, height: int = 420,
          top: int = 70) -> go.Figure:
  """Applies the shared layout: white surface, recessive grid, top legend."""
  fig.update_layout(
      template="plotly_white", font=FONT, width=width, height=height,
      margin=dict(l=80, r=30, t=top, b=70), paper_bgcolor="white",
      plot_bgcolor="white",
      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left",
                  x=0.0, bgcolor="rgba(255,255,255,0)"))
  fig.update_xaxes(gridcolor=GRID, linecolor=INK2, ticks="outside",
                   zeroline=False, title_standoff=8)
  fig.update_yaxes(gridcolor=GRID, linecolor=INK2, ticks="outside",
                   zeroline=False, title_standoff=8)
  fig.update_annotations(font=dict(size=15, color=INK))
  return fig


def save(fig: go.Figure, name: str) -> None:
  """Writes a figure as PDF (for LaTeX) and PNG (for review)."""
  FIG.mkdir(parents=True, exist_ok=True)
  fig.write_image(FIG / f"{name}.pdf")
  fig.write_image(FIG / f"{name}.png", scale=2)
  print("wrote", name, flush=True)


def first_cross(log_path: np.ndarray, c: float) -> float:
  """1-indexed first crossing of log c, or inf."""
  hit = np.flatnonzero(np.nan_to_num(log_path, nan=-np.inf) >= np.log(c))
  return float(hit[0] + 1) if hit.size else np.inf


def auc(x: np.ndarray, y: np.ndarray) -> float:
  """P(X > Y) + P(X = Y) / 2 by ranks."""
  allv = np.r_[x, y]
  ranks = np.argsort(np.argsort(allv)) + 1.0
  return float((ranks[:len(x)].sum() - len(x) * (len(x) + 1) / 2)
               / (len(x) * len(y)))


# --------------------------------------------------------------------------
# Black-box canaries.
# --------------------------------------------------------------------------


def load_pools() -> dict:
  """Loads the canary response pools written by collect_final.py."""
  z = np.load(DATA / "pools.npz")
  return {k: z[k] for k in z.files}


def canary_scores(pools: dict, key: str) -> tuple[list, list]:
  """Per-canary score arrays from P and from Q."""
  n_arms = int(pools["canary"].max()) + 1
  pre = [pools[key][(pools["canary"] == k) & (pools["source"] == 0)]
         for k in range(n_arms)]
  post = [pools[key][(pools["canary"] == k) & (pools["source"] == 1)]
          for k in range(n_arms)]
  return pre, post


def simulate_monitor(pre: list, post: list, policy: str, nu: int,
                     horizon: int, reps: int, n_archive: int,
                     fixed_arm: int = 0, seed: int = 0) -> np.ndarray:
  """Returns log-SR paths, shape (reps, horizon), from shuffled pools."""
  paths = np.full((reps, horizon), np.nan)
  for r in range(reps):
    rng = np.random.default_rng(seed + r)
    np.random.seed(seed + r)
    shuffled = [rng.permutation(a) for a in pre]
    archive = [a[:n_archive] for a in shuffled]
    stream = [a[n_archive:] for a in shuffled]
    after = [rng.permutation(a) for a in post]
    mon = conformal.Monitor(policy, len(pre), fixed_arm=fixed_arm,
                            archives=archive, warm_start=True)
    paths[r] = conformal.run_episode(mon, stream, after, nu, horizon)["log_sr"]
  return paths


def analyze_canaries(pools: dict, reps: int, prefix: str = "smol",
                     key: str = "proxy", tokens_per_query: float | None = None,
                     policies_subset: bool = False) -> dict:
  """Black-box monitoring on one pool: heterogeneity, validity, delay."""
  pre, post = canary_scores(pools, key)
  n_arms = len(pre)
  aucs = np.array([auc(post[k], pre[k]) for k in range(n_arms)])
  best = int(np.argmax(np.abs(aucs - 0.5)))
  worst = int(np.argmin(np.abs(aucs - 0.5)))
  res = {"auc": aucs.tolist(), "best_arm": best, "worst_arm": worst}
  n_archive = 100 if min(len(a) for a in pre) >= 250 else 50
  stream_len = min(len(a) for a in pre) - n_archive
  null_h = min(1200, stream_len * n_arms // 2)
  nu = min(150, stream_len - 20)
  post_h = min(len(a) for a in post)
  policies = {"Round-Robin": ("round_robin", 0), "UCB (p-values)": ("ucb", 0),
              "Best Canary (oracle)": ("fixed", best),
              "Worst Canary": ("fixed", worst), "Peeking": ("peek", 0)}
  if policies_subset:
    policies.pop("Peeking")
  cs = [100, 1000]
  res["null"], res["delay"] = {}, {}
  for name, (pol, arm) in policies.items():
    null = simulate_monitor(pre, pre, pol, 10**9, null_h, reps, n_archive,
                            arm, seed=1)
    run_max = np.fmax.accumulate(np.nan_to_num(null, nan=-np.inf), axis=1)
    alive = np.isfinite(null).mean(axis=0)
    cut = int(np.argmax(alive < 0.95)) if (alive < 0.95).any() else null_h
    res["null"][name] = {
        str(c): [float((run_max[:, m - 1] >= np.log(c)).mean())
                 for m in range(1, cut + 1)] for c in cs}
    chg = simulate_monitor(pre, post, pol, nu, nu + post_h, reps, n_archive,
                           arm, seed=2)
    delays = {}
    for c in cs:
      t = np.array([first_cross(p, c) for p in chg])
      before = float(np.mean(t <= nu))
      after = t[t > nu] - nu
      delays[str(c)] = {
          "false_before": before,
          "detected": float(np.mean(np.isfinite(after))),
          "median": float(np.median(after)) if after.size else None,
          "values": [float(x) if np.isfinite(x) else None for x in after]}
    res["delay"][name] = delays
    print(prefix, name, {c: (d["median"], d["detected"])
                         for c, d in delays.items()}, flush=True)
  res.update(null_h=null_h, nu=nu, post_h=post_h, n_archive=n_archive,
             tokens_per_query=tokens_per_query)
  # White-box reference: request-level likelihood ratios on the same pools.
  if "logq" in pools:
    white = {}
    for name, num in (("Q Known", "logq"), ("Surrogate", "logs")):
      lr_pre = [(pools[num] - pools["logp"])[(pools["canary"] == k)
                                              & (pools["source"] == 1)]
                for k in range(n_arms)]
      seqs = np.concatenate(lr_pre)
      rng = np.random.default_rng(3)
      ts = []
      for _ in range(reps):
        path = detectors.sr_path(rng.permutation(seqs)[None, :60])[0]
        ts.append(first_cross(path, 1000))
      white[name] = float(np.median(ts))
    res["white_box_median_queries"] = white
  return res


def fig_canaries(res: dict, pools: dict, name: str) -> None:
  """Three panels: per-canary AUC, false alarms, and delay by policy."""
  fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                      column_widths=[0.3, 0.33, 0.37],
                      subplot_titles=("Canaries Differ In Signal",
                                      "False Alarms Under No Change, c = 1000",
                                      "Delay After The Switch, c = 1000"))
  aucs = np.array(res["auc"])
  order = np.argsort(-np.abs(aucs - 0.5))
  doms = [str(d) for d in pools["domains"]]
  dom_color = dict(zip(sorted(set(doms)), (BLUE, ORANGE, AQUA, VIOLET)))
  shown = set()
  for rank, k in enumerate(order):
    fig.add_bar(x=[rank + 1], y=[abs(aucs[k] - 0.5)],
                marker=dict(color=dom_color[doms[k]], line=dict(width=0)),
                name=doms[k].title(), legendgroup=doms[k],
                showlegend=doms[k] not in shown, row=1, col=1)
    shown.add(doms[k])
  fig.update_xaxes(title_text="Canary (Sorted)", row=1, col=1, dtick=2)
  fig.update_yaxes(title_text="|AUC − 0.5| Of Score", row=1, col=1)
  c_null = "1000"
  colors = {"Round-Robin": BLUE, "UCB (p-values)": GREEN,
            "Best Canary (oracle)": VIOLET, "Worst Canary": INK2,
            "Peeking": RED}
  for pol in ("Round-Robin", "UCB (p-values)", "Peeking"):
    curve = res["null"][pol][c_null]
    fig.add_scatter(x=np.arange(1, len(curve) + 1), y=curve, mode="lines",
                    line=dict(color=colors[pol], width=2.5), name=pol,
                    row=1, col=2)
  m = np.arange(1, res["null_h"] + 1)
  fig.add_scatter(x=m, y=np.minimum(1, m / 1000), mode="lines",
                  line=dict(color=INK, width=2, dash="dash"),
                  name="Bound m / c", row=1, col=2)
  fig.update_xaxes(title_text="Queries m", row=1, col=2)
  fig.update_yaxes(title_text="P(Alarm By m)", row=1, col=2)
  for pol in ("Worst Canary", "Round-Robin", "UCB (p-values)",
              "Best Canary (oracle)"):
    vals = [v for v in res["delay"][pol]["1000"]["values"] if v is not None]
    fig.add_box(y=vals, name=pol.replace(" (", "<br>(").replace(
        "Worst Canary", "Worst<br>Canary").replace("Best Canary", "Best<br>Canary"),
                marker=dict(color=colors[pol], size=4),
                line=dict(color=colors[pol], width=2), boxpoints=False,
                showlegend=False, row=1, col=3)
  fig.update_yaxes(title_text="Queries To Alarm", type="log", row=1, col=3,
                   tickvals=[1, 3, 10, 30, 100, 300], ticktext=[
                       "1", "3", "10", "30", "100", "300"])
  style(fig, width=1350, height=430, top=95)
  fig.update_layout(legend=dict(y=1.13))
  save(fig, name)


# --------------------------------------------------------------------------
# Dilution: blending vs routing.
# --------------------------------------------------------------------------


def request_info(pools: dict, eps: np.ndarray) -> np.ndarray:
  """KL(R_eps || P) per request, averaged over canaries (Monte Carlo)."""
  n_arms = int(pools["canary"].max()) + 1
  out = np.zeros(len(eps))
  for k in range(n_arms):
    lr_p = (pools["logq"] - pools["logp"])[(pools["canary"] == k)
                                            & (pools["source"] == 0)]
    lr_q = (pools["logq"] - pools["logp"])[(pools["canary"] == k)
                                            & (pools["source"] == 1)]
    for i, e in enumerate(eps):
      out[i] += ((1 - e) * dilution.blend_log_factor(lr_p, e).mean()
                 + e * dilution.blend_log_factor(lr_q, e).mean())
  return out / n_arms


def analyze_dilution(pools: dict, reps: int) -> dict:
  """Information curves, detection collapse, budgets, and routing runs."""
  res = {}
  blend = {}
  for f in sorted(DATA.glob("blend_*.npz")):
    e = float(f.stem.split("_")[1])
    z = np.load(f)
    blend[e] = {k: z[k].astype(np.float64) for k in z.files}
  base = blend[0.0]
  tok_info = np.array([base[f"info_{e}"].mean() for e in EPS_GRID])
  res["token_info"] = dict(zip(map(str, EPS_GRID), tok_info.tolist()))
  res["chi2_median"] = float(np.median(np.expm1(base["log1p_chi2"])))
  res["chi2_mean_trim"] = float(np.mean(np.minimum(
      np.expm1(base["log1p_chi2"]), 1e3)))
  res["kl_qp"] = float(base["kl_qp"].mean())
  # Effective exponent: slope of log I vs log eps at small eps.
  small = np.array(EPS_GRID) <= 0.1
  res["token_slope"] = float(np.polyfit(np.log(np.array(EPS_GRID)[small]),
                                        np.log(tok_info[small]), 1)[0])
  tokens_per_req = float(pools["n_tok"].mean())
  fine = np.logspace(-8, 0, 81)
  req_info = request_info(pools, fine)
  res["request_info"] = dict(zip(map(float, fine), req_info.tolist()))
  res["tokens_per_request"] = tokens_per_req
  res["request_slope_small"] = float(np.polyfit(
      np.log(fine[fine <= 1e-2]), np.log(req_info[fine <= 1e-2]), 1)[0])
  res["request_slope_mid"] = float(np.polyfit(
      np.log(fine[(fine >= 0.05) & (fine <= 0.5)]),
      np.log(req_info[(fine >= 0.05) & (fine <= 0.5)]), 1)[0])

  # Detection on blend streams: oracle lambda = eps and a lambda-grid mixture.
  c = 1000.0
  grid = [0.05, 0.1, 0.2, 0.35, 0.5, 1.0]
  res["blend_detect"] = {}
  collapse = {}
  for e, z in sorted(blend.items()):
    if e == 0.0:
      continue
    lr = z["logq"] - z["logp"]
    oracle = detectors.sr_path(dilution.blend_log_factor(lr, e))
    mix = detectors.mixture_sr_path(
        np.stack([dilution.blend_log_factor(lr, g) for g in grid]))
    t_or = np.array([first_cross(p, c) for p in oracle])
    t_mix = np.array([first_cross(p, c) for p in mix])
    cum_info = np.cumsum(z[f"info_{e}"] if f"info_{e}" in z
                         else z["kl_qp"], axis=1)
    sub_before = [float(z["src"][i, :int(t)].sum()) if np.isfinite(t)
                  else None for i, t in enumerate(t_mix)]
    res["blend_detect"][str(e)] = {
        "oracle_median": float(np.median(t_or)),
        "oracle_detected": float(np.isfinite(t_or).mean()),
        "mix_median": float(np.median(t_mix)),
        "mix_detected": float(np.isfinite(t_mix).mean()),
        "info_per_token": float(z[f"info_{e}"].mean()) if f"info_{e}" in z
                          else None,
        "substituted_before_alarm_median": float(np.median(
            [s for s in sub_before if s is not None])) if any(
                s is not None for s in sub_before) else None}
    horizon = lr.shape[1]
    collapse[e] = (cum_info.mean(0) / np.log(c),
                   [(t_mix <= h).mean() for h in range(1, horizon + 1)])
  res["collapse"] = {str(e): [a.tolist(), b] for e, (a, b) in collapse.items()}

  # Routing on request pools: request-level lambda-grid mixture SR.
  lr_req = {s: (pools["logq"] - pools["logp"])[pools["source"] == s]
            for s in (0, 1)}
  res["route_detect"] = {}
  rng = np.random.default_rng(5)
  for e in (0.01, 0.02, 0.05, 0.1, 0.2, 0.35):
    n_req = int(min(4000, 60 / e))
    times, subs = [], []
    for _ in range(reps):
      from_q = rng.random(n_req) < e
      lr = np.where(from_q, rng.choice(lr_req[1], n_req),
                    rng.choice(lr_req[0], n_req))
      mix = detectors.mixture_sr_path(
          np.stack([dilution.blend_log_factor(lr[None, :], g)
                    for g in grid]))[0]
      t = first_cross(mix, c)
      times.append(t)
      subs.append(from_q[:int(t)].sum() * tokens_per_req if np.isfinite(t)
                  else np.nan)
    times = np.array(times)
    res["route_detect"][str(e)] = {
        "median_requests": float(np.median(times)),
        "detected": float(np.isfinite(times).mean()),
        "substituted_tokens_median": float(np.nanmedian(subs))}
  # Interim per-turn routing traces: token-level vs turn-level factors.
  res["interim_mix"] = {}
  for share in ("0.1", "0.3"):
    path = Path(f"data/traces/smol_mix{share}.npz")
    if not path.exists():
      continue
    z = np.load(path)
    lr = z["logq"].astype(float) - z["logp"].astype(float)
    tok_mix = detectors.mixture_sr_path(
        np.stack([dilution.blend_log_factor(lr, g) for g in grid]))
    det_tok = np.mean([np.isfinite(first_cross(p, 1e4)) for p in tok_mix])
    det_turn = []
    for _, sums in dilution.turn_log_ratios(lr, z["turn"]):
      p_ = detectors.mixture_sr_path(np.stack(
          [dilution.blend_log_factor(sums[None, :], g) for g in grid]))[0]
      det_turn.append(np.isfinite(first_cross(p_, 1e4)))
    res["interim_mix"][share] = {"token_level": float(det_tok),
                                 "turn_level": float(np.mean(det_turn)),
                                 "realized_share": float(z["src"].mean())}
  # Budgets: largest substituted-token count with detection prob <= 1/2.
  horizons = np.logspace(2, 7, 26)
  alpha, beta = 0.01, 0.5
  res["budget_h"] = horizons.tolist()
  # Rigorous for every eps (Proposition 2):
  # KL(r_t || p_t) <= min(log(1 + eps^2 chi^2_t), eps KL(q_t || p_t)).
  chi2 = np.expm1(base["log1p_chi2"]).ravel()
  eps_b = np.logspace(-6, 0, 61)
  kl_tok = base["kl_qp"].ravel()
  info_ub = np.array([np.minimum(np.log1p(e * e * chi2), e * kl_tok).mean()
                      for e in eps_b])
  res["token_info_upper"] = dict(zip(map(float, eps_b), info_ub.tolist()))
  res["budget_blend"] = dilution.undetectable_budget(
      eps_b, info_ub, horizons, alpha, beta).tolist()
  res["budget_route"] = dilution.undetectable_budget(
      fine, req_info, horizons / tokens_per_req, alpha, beta,
      tokens_per_unit=tokens_per_req).tolist()
  return res


def fig_dilution(res: dict) -> None:
  """Three panels: information curves, collapse, and the budget law."""
  fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.09,
                      subplot_titles=("Information Per Token",
                                      "Detection Tracks Information",
                                      "Undetectable Substitution"))
  eps = np.array([float(k) for k in res["token_info"]])
  tok = np.array(list(res["token_info"].values()))
  fine = np.array([float(k) for k in res["request_info"]])
  req = np.array(list(res["request_info"].values())) / res[
      "tokens_per_request"]
  fig.add_scatter(x=eps, y=tok, mode="lines+markers", name="Blend Per Token",
                  line=dict(color=BLUE, width=2.5), marker=dict(size=9),
                  row=1, col=1)
  fig.add_scatter(x=fine, y=req, mode="lines", name="Route Per Request",
                  line=dict(color=ORANGE, width=2.5), row=1, col=1)
  ref = tok[0] * (eps / eps[0]) ** 2
  fig.add_scatter(x=eps, y=ref, mode="lines", name="Slope 2",
                  line=dict(color=INK2, width=1.5, dash="dot"), row=1, col=1)
  ref1 = req[-1] * fine
  fig.add_scatter(x=fine, y=ref1, mode="lines", name="Slope 1",
                  line=dict(color=INK2, width=1.5, dash="dash"), row=1, col=1)
  fig.update_xaxes(type="log", title_text="Substitution Rate ε", row=1, col=1,
                   range=[-4, 0.05], dtick=1)
  fig.update_yaxes(type="log", title_text="KL(r‖p), Nats Per Token",
                   row=1, col=1, dtick=1, exponentformat="power",
                   range=[-5, 0.5])
  palette = [BLUE, AQUA, VIOLET, ORANGE, RED]
  for (e, (x, y)), col in zip(sorted(res["collapse"].items(),
                                     key=lambda kv: float(kv[0])), palette):
    fig.add_scatter(x=x, y=y, mode="lines", name=f"ε = {float(e):g}",
                    line=dict(color=col, width=2.5), row=1, col=2)
  fig.update_xaxes(title_text="Cumulative Information / log c", row=1, col=2,
                   range=[0, 3])
  fig.update_yaxes(title_text="P(Alarm By t)", row=1, col=2, range=[0, 1.02])
  h = np.array(res["budget_h"])
  fig.add_scatter(x=h, y=res["budget_blend"], mode="lines",
                  line=dict(color=BLUE, width=3), showlegend=False,
                  row=1, col=3)
  fig.add_scatter(x=h, y=res["budget_route"], mode="lines",
                  line=dict(color=ORANGE, width=3), showlegend=False,
                  row=1, col=3)
  fig.add_scatter(x=h, y=res["budget_blend"][0] * np.sqrt(h / h[0]),
                  mode="lines", line=dict(color=INK2, width=1.5, dash="dot"),
                  showlegend=False, row=1, col=3)
  fig.add_annotation(x=np.log10(h[-6]), y=np.log10(res["budget_blend"][-6]),
                     text="Blend (Rigorous Bound)", showarrow=False, yshift=22,
                     xref="x3", yref="y3", font=dict(color=BLUE))
  fig.add_annotation(x=np.log10(h[-4]),
                     y=np.log10(res["budget_blend"][0] * np.sqrt(h[-4] / h[0])),
                     text="√H If χ² Bounded", showarrow=False, yshift=18,
                     xref="x3", yref="y3", font=dict(color=INK2))
  fig.add_annotation(x=np.log10(h[-6]), y=np.log10(res["budget_route"][-6]),
                     text="Route: Bounded", showarrow=False, yshift=-20,
                     xref="x3", yref="y3", font=dict(color=ORANGE))
  fig.update_xaxes(type="log", title_text="Horizon H (Tokens)", row=1, col=3,
                   dtick=1)
  fig.update_yaxes(type="log", title_text="Substituted Tokens", row=1, col=3,
                   dtick=1)
  style(fig, width=1350, height=440, top=110)
  fig.update_layout(legend=dict(y=1.16))
  save(fig, "dilution")


# --------------------------------------------------------------------------
# Interim recap as a Plotly figure.
# --------------------------------------------------------------------------


def fig_access_ladder() -> None:
  """Median delay at c = 1e4 by access level (numbers from the interim run)."""
  levels = ["Q Known", "Q Known, Top-20", "Q Known, Top-5", "Q Known, Top-1",
            "Surrogate", "Surrogate, Top-20"]
  delay = {"nanoGPT": [21, 22, 26.5, 47, 48.5, 49.5],
           "SmolLM2": [17.5, 18, 28, 51, 32.5, 36.5],
           "GPT-2": [29.5, 47.5, 56, 110.5, 62.5, 148.5]}
  fig = go.Figure()
  for (pair, vals), col in zip(delay.items(), (BLUE, ORANGE, AQUA)):
    fig.add_bar(y=levels, x=vals, name=pair, orientation="h",
                marker=dict(color=col, line=dict(color="white", width=2)))
  fig.update_layout(barmode="group", bargap=0.25)
  fig.update_yaxes(autorange="reversed")
  fig.update_xaxes(title_text="Median Tokens To Alarm After The Switch "
                   "(c = 10⁴)")
  style(fig, width=1000, height=400, top=50)
  fig.update_layout(margin=dict(l=170))
  save(fig, "access_ladder")


# --------------------------------------------------------------------------
# Live APIs.
# --------------------------------------------------------------------------

API = Path("data/api")
API_P = "openai/gpt-4o-2024-08-06"
API_SWITCHES = {"Cheaper Model (gpt-4o-mini)": "openai/gpt-4o-mini",
                "Version Update (gpt-4o-2024-11-20)":
                    "openai/gpt-4o-2024-11-20"}
N_ARCHIVE_API = 100


def load_api(model: str, mode: str) -> list[dict]:
  """Loads successful API records with log-probabilities."""
  path = API / f"{model.replace('/', '_')}_{mode}.jsonl"
  if not path.exists():
    return []
  recs = [json.loads(x) for x in path.read_text().splitlines()]
  return [r for r in recs if "error" not in r and r.get("top")]


def _top_vector(rec: dict, vocab: list[str]) -> np.ndarray:
  """First-position log-probs on ``vocab``; missing tokens get the floor."""
  top = rec["top"][0]
  floor = min(top.values())
  return np.array([top.get(v, floor) for v in vocab])


def _tv_top(a: dict, b: dict) -> float:
  """Total variation between two top-20 laws, on the union of tokens."""
  keys = set(a) | set(b)
  fa, fb = min(a.values()), min(b.values())
  pa = np.exp([a.get(k, fa) for k in keys])
  pb = np.exp([b.get(k, fb) for k in keys])
  return float(0.5 * np.abs(pa - pb).sum())


def api_logprob_scores(p_recs: list[dict], other: list[dict]) -> tuple:
  """Scores = mean |log-prob - archive median| on the archive's top tokens.

  The first N_ARCHIVE_API calls to P per canary form the archive; the score is
  a fixed function of a response given the archive, so the remaining calls are
  exchangeable under no change.
  """
  n_arms = 1 + max(r["canary"] for r in p_recs)
  pre, post, tv_same, tv_diff = [], [], [], []
  for k in range(n_arms):
    pk = sorted([r for r in p_recs if r["canary"] == k],
                key=lambda r: r["rep"])
    ok = [r for r in other if r["canary"] == k]
    arch, rest = pk[:N_ARCHIVE_API], pk[N_ARCHIVE_API:]
    vocab = sorted({t for r in arch for t in r["top"][0]})
    ref = np.median([_top_vector(r, vocab) for r in arch], axis=0)

    def score(r, vocab=vocab, ref=ref):
      return float(np.abs(_top_vector(r, vocab) - ref).mean())

    pre.append(np.array([score(r) for r in rest]))
    post.append(np.array([score(r) for r in ok]))
    for i in range(min(50, len(rest) - 1)):
      tv_same.append(_tv_top(rest[i]["top"][0], rest[i + 1]["top"][0]))
      if i < len(ok):
        tv_diff.append(_tv_top(rest[i]["top"][0], ok[i]["top"][0]))
  return pre, post, np.array(tv_same), np.array(tv_diff)


def pools_from_lists(pre: list, post: list) -> dict:
  """Packs per-canary score lists into the pools layout of analyze_canaries."""
  canary = np.concatenate([np.full(len(a), k) for k, a in enumerate(pre)]
                          + [np.full(len(a), k) for k, a in enumerate(post)])
  source = np.concatenate([np.zeros(sum(map(len, pre))),
                           np.ones(sum(map(len, post)))])
  score = np.concatenate(list(pre) + list(post))
  return {"canary": canary, "source": source, "score": score,
          "domains": np.array(["code"] * 3 + ["facts"] * 3 + ["math"] * 3
                              + ["creative"] * 3)}


def analyze_api(reps: int) -> dict:
  """Live-API canaries: honest noise, and detection of two real switches."""
  res = {}
  p_lp = load_api(API_P, "logprob")
  if not p_lp:
    return res
  res["fingerprints"] = sorted({str(r["fingerprint"]) for r in p_lp})
  for name, model in {"Null (Same Model)": API_P, **API_SWITCHES}.items():
    if model == API_P:
      half = [r for r in p_lp if r["rep"] >= 200]
      base = [r for r in p_lp if r["rep"] < 200]
      pre, post, tv_same, tv_diff = api_logprob_scores(base, half)
    else:
      other = load_api(model, "logprob")
      if not other:
        continue
      pre, post, tv_same, tv_diff = api_logprob_scores(p_lp, other)
    pools = pools_from_lists(pre, post)
    out = analyze_canaries(pools, reps, prefix=f"api {name}", key="score",
                           tokens_per_query=1.0, policies_subset=True)
    out["tv_same_median"] = float(np.median(tv_same))
    out["tv_diff_median"] = float(np.median(tv_diff))
    out["tv_same_q90"] = float(np.quantile(tv_same, 0.9))
    res[name] = out
  # Text canaries: self-reported mean log-prob per response.
  p_tx = load_api(API_P, "text")
  for name, model in API_SWITCHES.items():
    other = load_api(model, "text")
    if not p_tx or not other:
      continue
    n_arms = 12
    pre = [np.array([np.mean(r["logprobs"]) for r in p_tx
                     if r["canary"] == k]) for k in range(n_arms)]
    post = [np.array([np.mean(r["logprobs"]) for r in other
                      if r["canary"] == k]) for k in range(n_arms)]
    out = analyze_canaries(pools_from_lists(pre, post), reps,
                           prefix=f"api text {name}", key="score",
                           tokens_per_query=64.0, policies_subset=True)
    res[f"text {name}"] = out
  return res


def fig_api(res: dict) -> None:
  """Honest noise vs switch, and delay by policy, for live APIs."""
  names = [n for n in ("Null (Same Model)", *API_SWITCHES) if n in res]
  fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                      column_widths=[0.42, 0.58],
                      subplot_titles=("First-Token Top-20 Drift (TV)",
                                      "Queries From Switch To Alarm, c = 1000"))
  cols = {"Null (Same Model)": INK2, list(API_SWITCHES)[0]: ORANGE,
          list(API_SWITCHES)[1]: BLUE}
  short = {"Null (Same Model)": "Same Model", list(API_SWITCHES)[0]:
           "→ gpt-4o-mini", list(API_SWITCHES)[1]: "→ 2024-11-20"}
  for n in names:
    y = res[n]["tv_same_median"] if n == names[0] else res[n][
        "tv_diff_median"]
    fig.add_bar(x=[short[n]], y=[y], marker=dict(color=cols[n]),
                showlegend=False, row=1, col=1,
                text=[f"{y:.3f}"], textposition="outside")
  fig.update_yaxes(title_text="Median TV Between Calls", row=1, col=1,
                   type="log")
  for n in names[1:]:
    for j, pol in enumerate(("Round-Robin", "UCB (p-values)",
                             "Best Canary (oracle)")):
      vals = [v for v in res[n]["delay"][pol]["1000"]["values"]
              if v is not None]
      fig.add_box(y=vals, x=[pol.replace(" (", "<br>(")] * len(vals),
                  name=short[n], legendgroup=n, showlegend=j == 0,
                  marker=dict(color=cols[n]), line=dict(color=cols[n]),
                  boxpoints=False, row=1, col=2)
  fig.update_layout(boxmode="group")
  fig.update_yaxes(title_text="Queries", type="log", row=1, col=2)
  style(fig, width=1250, height=420, top=95)
  fig.update_layout(legend=dict(y=1.13, x=0.45))
  save(fig, "api")


def main() -> None:
  """Runs the requested analyses and writes numbers.json."""
  parser = argparse.ArgumentParser()
  parser.add_argument("--reps", type=int, default=300)
  parser.add_argument("--only", default="ladder,canary,dilution,api")
  args = parser.parse_args()
  OUT.mkdir(parents=True, exist_ok=True)
  path = OUT / "numbers.json"
  numbers = json.loads(path.read_text()) if path.exists() else {}
  todo = args.only.split(",")
  if "ladder" in todo:
    fig_access_ladder()
  pools = load_pools() if (DATA / "pools.npz").exists() else None
  if "canary" in todo and pools is not None:
    res = analyze_canaries(pools, args.reps,
                           tokens_per_query=float(pools["n_tok"].mean()))
    numbers["canary_smol"] = {k: v for k, v in res.items() if k != "null"}
    fig_canaries(res, pools, "canary_smol")
  if "dilution" in todo and pools is not None:
    res = analyze_dilution(pools, args.reps)
    numbers["dilution"] = res
    fig_dilution(res)
  if "api" in todo:
    res = analyze_api(args.reps)
    if res:
      numbers["api"] = {n: ({k: v for k, v in r.items() if k != "null"}
                            if isinstance(r, dict) else r)
                        for n, r in res.items()}
      fig_api(res)
  path.write_text(json.dumps(numbers, indent=1))


if __name__ == "__main__":
  main()
