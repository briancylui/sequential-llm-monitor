"""Monte Carlo summaries with standard errors for the final report.

Every quantity in the paper that is an expectation or a probability is
estimated here as a sample average over independent runs (streams), and is
reported with its Monte Carlo standard error (MCSE): sd / sqrt(n) for a mean,
sqrt(p (1 - p) / n) for a proportion. Inference only: the script replays
e-detectors on saved teacher-forced traces in data/traces/. Extra runs stored
with the suffix "_x" (a different seed) are pooled with the original runs.

Writes results/final/mc.json and results/final/figures/dist.{pdf,png}.

Usage: python experiments/final_mc.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

from modelwatch import detectors

TRACES = Path("data/traces")
OUT = Path("results/final")
FIG = OUT / "figures"
PAIRS = ("nano", "smol", "gpt2")
TILT_KEYS = ("tilt-0.5", "tilt-0.25", "tilt-0.1", "tilt0.1", "tilt0.25",
             "tilt0.5")
ALPHA = 0.05
A_MAIN = 10_000
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID, RED = "#191919", "#666666", "#e6e6e6", "#ec4647"


def load(pair: str, run: str) -> dict:
  """Loads a trace and pools the extra-seed runs, if any, along streams."""
  parts = []
  for name in (f"{pair}_{run}", f"{pair}_{run}_x"):
    f = TRACES / f"{name}.npz"
    if f.exists():
      z = np.load(f, allow_pickle=True)
      parts.append({k: z[k] for k in z.files if k != "domains"})
  out = {}
  for k in parts[0]:
    arrays = [p[k] for p in parts]
    out[k] = np.concatenate(arrays, 0) if arrays[0].ndim >= 1 else arrays[0]
  return out


def mean_se(x: np.ndarray) -> dict:
  """Sample mean and its MCSE over independent runs."""
  x = np.asarray(x, float)
  n = x.size
  se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
  return {"mean": float(x.mean()), "se": se, "n": int(n)}


def prop_se(hits: np.ndarray) -> dict:
  """Sample proportion and its binomial MCSE."""
  hits = np.asarray(hits, bool)
  n = hits.size
  p = float(hits.mean())
  return {"p": p, "se": float(np.sqrt(p * (1 - p) / n)), "n": int(n)}


def factors(z: dict) -> dict:
  """Log e-factors per variant; the tilt is a grid mixed by the detector."""
  out = {"Q Known": z["logq"] - z["logp"]}
  for k in (20, 5, 1):
    out[f"Q Known, Top-{k}"] = z[f"q_k{k}"]
  out["Surrogate"] = z["logs"] - z["logp"]
  out["Model-Free Tilt"] = np.stack([z[k] for k in TILT_KEYS])
  return out


def stat_path(lf: np.ndarray, kind: str) -> np.ndarray:
  """Log e-SR or e-CUSUM path; a grid of bets is mixed with equal weights."""
  if lf.ndim == 3:
    if kind == "e-SR":
      return detectors.mixture_sr_path(lf)
    stacked = np.stack([detectors.cusum_path(x) for x in lf])
    m = stacked.max(0)
    return m + np.log(np.exp(stacked - m).mean(0))
  if kind == "e-SR":
    return detectors.sr_path(lf)
  return detectors.cusum_path(lf)


def growth(lf: np.ndarray) -> np.ndarray:
  """Per-run mean log-factor (the best arm for a grid of bets)."""
  if lf.ndim == 3:
    best = int(np.argmax(lf.mean((1, 2))))
    return lf[best].mean(1)
  return lf.mean(1)


def delay_summary(t: np.ndarray, nu: np.ndarray, horizon: int) -> dict:
  """Detection delay T - nu on runs with T > nu, with MCSE.

  Runs not detected by the horizon are censored at the horizon, so the mean
  is then a lower bound on the conditional mean delay; "detected" reports
  the share of runs that alarmed after nu and by the horizon.
  """
  after = t > nu
  d = np.minimum(t, horizon)[after] - nu[after]
  out = {"early": prop_se(~after),
         "detected": prop_se(np.isfinite(t[after])),
         "censored": bool(~np.isfinite(t[after]).all())}
  out["delay"] = mean_se(d) if d.size else None
  out["median"] = float(np.median(d)) if d.size else None
  return out


def nu_of(z: dict) -> np.ndarray:
  return (z["src"] == 0).sum(1)


def unigram_log_factor(train_p: np.ndarray, train_q: np.ndarray,
                       x: np.ndarray) -> np.ndarray:
  """A naive factor that treats tokens as i.i.d. unigrams (not valid)."""
  v = int(max(train_p.max(), train_q.max(), x.max())) + 1
  cp = np.bincount(train_p.astype(int).ravel(), minlength=v) + 0.5
  cq = np.bincount(train_q.astype(int).ravel(), minlength=v) + 0.5
  return (np.log(cq / cq.sum()) - np.log(cp / cp.sum()))[x.astype(int)]


def validity() -> dict:
  """P(T <= m) under no change, against the bound m / A."""
  res = {}
  for pair in PAIRS:
    null, alt = load(pair, "null"), load(pair, "alt")
    n, m = null["logp"].shape
    half = n // 2
    lfs = factors(null)
    lfs = {k: lfs[k] for k in ("Q Known", "Surrogate", "Model-Free Tilt")}
    r = {"runs": int(n), "m": int(m)}
    for name, lf in lfs.items():
      for kind in ("e-SR", "e-CUSUM"):
        path = stat_path(lf, kind)
        r[f"{name} {kind}"] = {
            str(a): prop_se(detectors.first_crossing(path, a) <= m)
            for a in (100, 1000, A_MAIN)}
    # The naive factor is fit on half of the null runs and tested on the rest.
    naive = unigram_log_factor(null["token"][:half], alt["token"],
                               null["token"][half:])
    path = detectors.sr_path(naive)
    r["Naive I.I.D. Unigram e-SR"] = {
        str(a): prop_se(detectors.first_crossing(path, a) <= m)
        for a in (100, 1000, A_MAIN)}
    r["bound"] = {str(a): min(1.0, m / a) for a in (100, 1000, A_MAIN)}
    res[pair] = r
  return res


def baselines(null: dict, alt: dict) -> dict:
  """Classical baselines calibrated to 5% false alarms on the null runs."""
  m = null["logp"].shape[1]

  def resid(z):
    y = -z["logp"] - z["H"]
    v = np.maximum(z["V"], 1e-3)
    return y, z["V"], y / np.sqrt(v)

  _, _, zn = resid(null)
  h = np.quantile(detectors.gaussian_cusum_path(zn[:, :m]).max(1), 0.95)
  y, v, za = resid(alt)
  t_g = detectors.first_crossing(
      np.log(np.maximum(detectors.gaussian_cusum_path(za), 1e-300)), h)
  block = 128 if alt["logp"].shape[1] >= 600 else 64
  zc = norm.ppf(1 - ALPHA / (2 * max(m // block, 1)))
  t_b = detectors.block_z_alarm(y, v, block, zc)
  return {"Gaussian CUSUM On Surprisal (Calibrated)": t_g,
          "Blocked z-Test, Bonferroni": t_b}


def delays() -> dict:
  """Detection delay on runs from Q (change at token 0), A = 10^4."""
  res = {}
  for pair in PAIRS:
    alt, null = load(pair, "alt"), load(pair, "null")
    n, horizon = alt["logp"].shape
    nu = np.zeros(n)
    r = {"runs": int(n), "horizon": int(horizon),
         "kl": mean_se(alt["kl_qp"].mean(1))}
    lfs = factors(alt)
    for name, lf in lfs.items():
      g = mean_se(growth(lf))
      kinds = ("e-SR", "e-CUSUM") if "Top" not in name else ("e-SR",)
      for kind in kinds:
        t = detectors.first_crossing(stat_path(lf, kind), A_MAIN)
        s = delay_summary(t, nu, horizon)
        s["growth"] = g
        s["first_order"] = (float(np.log(A_MAIN) / g["mean"])
                            if g["mean"] > 0 else None)
        r[f"{name} {kind}"] = s
    for name, t in baselines(null, alt).items():
      r[name] = delay_summary(t, nu, horizon)
    res[pair] = r
  return res


def sr_vs_cusum() -> dict:
  """Delay after a mid-stream switch, at the same threshold and matched."""
  res = {}
  for pair in PAIRS:
    z, null = load(pair, "chg"), load(pair, "null")
    nu = nu_of(z)
    horizon = z["logp"].shape[1]
    m = int(nu.min())
    r = {"runs": int(len(nu)), "null_runs": int(null["logp"].shape[0]),
         "nu_min": m}
    for name in ("Q Known", "Surrogate", "Model-Free Tilt"):
      lf_c, lf_n = factors(z)[name], factors(null)[name]
      for kind in ("e-SR", "e-CUSUM"):
        pc, pn = stat_path(lf_c, kind), stat_path(lf_n, kind)[:, :m]
        row = {}
        for a in (1000, A_MAIN):
          t = detectors.first_crossing(pc, a)
          row[str(a)] = delay_summary(t, nu, horizon)
          row[str(a)]["null_alarm_by_m"] = prop_se(
              detectors.first_crossing(pn, a) <= m)
        # Threshold at which 5% of null runs alarm by m.
        peak = np.sort(pn.max(1))
        log_c = peak[int(np.ceil(0.95 * len(peak))) - 1] + 1e-9
        t = detectors.first_crossing(pc, np.exp(log_c))
        row["matched"] = delay_summary(t, nu, horizon)
        row["matched"]["log10_threshold"] = float(log_c / np.log(10))
        r[f"{name} {kind}"] = row
    res[pair] = r
  return res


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
  """Coverage and time to a single candidate, no change."""
  res = {}
  for pair in PAIRS:
    for run, truth in (("null", 0), ("alt", 1)):
      z = load(pair, run)
      alive = confidence_set(z)
      single = alive[truth] & (alive.sum(0) == 1)
      first = np.where(single.any(1), single.argmax(1) + 1, np.inf)
      res[f"{pair}_{run}"] = {
          "coverage": prop_se(alive[truth].all(1)),
          "identified": prop_se(np.isfinite(first)),
          "time": mean_se(first[np.isfinite(first)]),
          "median_time": float(np.median(first)),
          "times": first.tolist()}
  return res


def identify_then_detect(z: dict) -> tuple[np.ndarray, np.ndarray]:
  """Log factors and empty-set times when P is unknown in {P, Q, S}."""
  logs = np.stack([z["logp"], z["logq"], z["logs"]])
  alive = confidence_set(z)
  prev = np.concatenate([np.ones_like(alive[:, :, :1]), alive[:, :, :-1]], 2)
  den = np.where(prev, logs, -np.inf).max(0)
  out_n = (~prev).sum(0)
  num_terms = np.where(~prev, logs, -np.inf)
  top = num_terms.max(0)
  safe = np.where(np.isfinite(top), top, 0.0)
  num = safe + np.log(np.exp(num_terms - safe).sum(0) + 1e-300)
  num = num - np.log(np.maximum(out_n, 1))
  lf = np.where((out_n > 0) & np.isfinite(den), num - den, 0.0)
  empty = ~prev.any(0)
  t_empty = np.where(empty.any(1), empty.argmax(1) + 1, np.inf)
  return lf, t_empty


def infimum_detector(z: dict) -> np.ndarray:
  """min over candidates of the e-SR statistic built under each candidate."""
  logs = {"p": z["logp"], "q": z["logq"], "s": z["logs"]}
  paths = []
  for k in logs:
    others = [v for j, v in logs.items() if j != k]
    lf = np.logaddexp(*others) - np.log(2) - logs[k]
    paths.append(detectors.sr_path(lf))
  return np.min(np.stack(paths), 0)


def unify() -> dict:
  """Identify, then detect, against detectors that know more, A = 10^4."""
  res = {}
  for pair in PAIRS:
    z, null = load(pair, "chg"), load(pair, "null")
    nu = nu_of(z)
    horizon = z["logp"].shape[1]
    m = int(nu.min())
    lf, te = identify_then_detect(z)
    t_unk = np.minimum(
        detectors.first_crossing(detectors.sr_path(lf), A_MAIN), te)
    lfn, ten = identify_then_detect(null)
    tn = np.minimum(
        detectors.first_crossing(detectors.sr_path(lfn), A_MAIN), ten)
    mix = np.logaddexp(z["logq"], z["logs"]) - np.log(2) - z["logp"]
    rows = {
        "Oracle": detectors.first_crossing(
            detectors.sr_path(z["logq"] - z["logp"]), A_MAIN),
        "P Known": detectors.first_crossing(detectors.sr_path(mix), A_MAIN),
        "P Unknown": t_unk,
        "Infimum": detectors.first_crossing(infimum_detector(z), A_MAIN)}
    r = {"runs": int(len(nu)), "null_runs": int(len(tn)), "m": m}
    for name, t in rows.items():
      r[name] = delay_summary(t, nu, horizon)
    alive = confidence_set(z)
    single = alive[0] & (alive.sum(0) == 1)
    t_id = np.where(single.any(1), single.argmax(1) + 1, np.inf)
    r["identified_before_switch"] = prop_se(t_id <= nu)
    r["null_alarm_by_m"] = prop_se(tn <= m)
    r["null_alarm_by_m_infimum"] = prop_se(
        detectors.first_crossing(infimum_detector(null), A_MAIN) <= m)
    r["bound"] = ALPHA + m / A_MAIN
    r["bound_infimum"] = m / A_MAIN
    res[pair] = r
  return res


def style(fig: go.Figure, width: int, height: int, top: int = 60) -> None:
  """Shared layout, sized so text prints near 9 pt at full text width."""
  fig.update_layout(
      template="plotly_white", width=width, height=height,
      font=dict(family="Helvetica, Arial, sans-serif", size=22, color=INK),
      margin=dict(l=90, r=25, t=top, b=80),
      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0,
                  xanchor="left", font=dict(size=21)))
  fig.update_xaxes(gridcolor=GRID, linecolor=INK2, zeroline=False)
  fig.update_yaxes(gridcolor=GRID, linecolor=INK2, zeroline=False)
  fig.update_annotations(font=dict(size=22, color=INK))


def fig_dist() -> None:
  """Distributions across runs: delays (left) and null alarm times (right)."""
  alt, null = load("nano", "alt"), load("nano", "null")
  fig = make_subplots(
      rows=1, cols=2, horizontal_spacing=0.15,
      subplot_titles=("Detection delay, 256 runs",
                      "False alarms, 256 no-change runs"))
  names = (("Q Known", "Q known", BLUE),
           ("Q Known, Top-20", "Top-20", VIOLET),
           ("Surrogate", "Surrogate", ORANGE),
           ("Model-Free Tilt", "Tilt", AQUA))
  horizon = alt["logp"].shape[1]
  for key, label, col in names:
    t = detectors.first_crossing(stat_path(factors(alt)[key], "e-SR"),
                                 A_MAIN)
    d = np.minimum(t, horizon)
    # Violin of log10 delay, so the density is estimated on the log axis.
    fig.add_violin(y=np.log10(d), name=label, line=dict(color=col, width=2),
                   fillcolor=col, opacity=0.6, points="all", jitter=0.4,
                   pointpos=0, marker=dict(color=col, size=3),
                   box=dict(visible=True, width=0.25, fillcolor="white",
                            line=dict(color=INK, width=1.5)),
                   meanline=dict(visible=False), spanmode="hard",
                   showlegend=False, row=1, col=1)
  m = null["logp"].shape[1]
  grid = np.arange(1, m + 1)
  for key, label, col in names[::2]:
    for kind, dash in (("e-SR", "solid"), ("e-CUSUM", "dot")):
      t = detectors.first_crossing(stat_path(factors(null)[key], kind),
                                   A_MAIN)
      ecdf = (t[None, :] <= grid[:, None]).mean(1)
      fig.add_scatter(x=grid, y=ecdf, mode="lines",
                      name=f"{label}, {kind}",
                      line=dict(color=col, width=3, dash=dash), row=1, col=2)
  fig.add_scatter(x=grid, y=np.minimum(1, grid / A_MAIN), mode="lines",
                  name="Bound m / A", line=dict(color=INK, width=3,
                                                dash="dash"), row=1, col=2)
  ticks = [3, 10, 30, 100, 300]
  fig.update_yaxes(title_text="Delay (characters)",
                   tickvals=np.log10(ticks).tolist(),
                   ticktext=[str(v) for v in ticks], row=1, col=1)
  fig.update_xaxes(title_text="m (characters)", row=1, col=2)
  fig.update_yaxes(title_text="Share of runs with T ≤ m", row=1, col=2,
                   range=[0, 0.32])
  style(fig, 900, 560, top=60)
  fig.update_layout(margin=dict(b=150),
                    legend=dict(y=-0.24, yanchor="top", x=0.5,
                                xanchor="center", font=dict(size=20)))
  FIG.mkdir(parents=True, exist_ok=True)
  fig.write_image(FIG / "dist.pdf")
  fig.write_image(FIG / "dist.png", scale=2)


def second_order() -> dict:
  """First- and second-order delay values, log A/g and + v/g^2 + 1.

  The second-order value is the e-SR and e-CUSUM delay bound for i.i.d.
  increments (STATS 323 lecture notes, Lecture 9), with g the mean log
  e-factor under Q and v its long-run variance Var(S_n)/n across runs, so
  that dependence between tokens is counted. For tokens it is a reference
  value, not a guarantee.
  """
  res = {}
  for pair in PAIRS:
    r = {}
    for name, lf in factors(load(pair, "alt")).items():
      if lf.ndim == 3:
        lf = lf[int(np.argmax(lf.mean((1, 2))))]
      n = lf.shape[1]
      g = float(lf.mean())
      v = float(lf.sum(1).var(ddof=1) / n)
      r[name] = {"g": g, "v": v, "v_token": float(lf.var())}
      if g > 0:
        r[name]["first_order"] = float(np.log(A_MAIN) / g)
        r[name]["second_order"] = float(np.log(A_MAIN) / g + v / g**2 + 1)
    res[pair] = r
  return res


def main() -> None:
  OUT.mkdir(parents=True, exist_ok=True)
  res = {"validity": validity(), "delays": delays(),
         "sr_vs_cusum": sr_vs_cusum(), "identification": identification(),
         "unify": unify()}
  (OUT / "mc.json").write_text(json.dumps(res, indent=1))
  (OUT / "second_order.json").write_text(
      json.dumps(second_order(), indent=1))
  fig_dist()
  slim = {k: v for k, v in res.items() if k != "identification"}
  print(json.dumps(slim, indent=1)[:200])


if __name__ == "__main__":
  main()
