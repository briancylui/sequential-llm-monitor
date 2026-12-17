"""Compares ways to build the identification confidence sequence.

Every variant tests candidate theta with an e-process M_t(theta) whose
numerator bets on the other candidates, and keeps theta while the running
maximum of M_t(theta) stays below 1 / alpha. All variants are valid; they
differ in how the bet is chosen:

  Bayes mixture       average over the other candidates of their
                      whole-stream likelihood ratios (equivalently, bet each
                      token on the posterior-weighted predictive).
  Per-token mixture   bet each token on the equal-weight mixture of the
                      other candidates' conditionals (fixed weights).
  Plug-in             bet each token on the other candidate with the highest
                      likelihood so far (a predictable choice).
  Hedged plug-in      the plug-in bet, hedged as 1 - lam + lam * ratio and
                      mixed over a grid of lam.
  Oracle              bet on the true model (a benchmark only: it needs the
                      unknown truth).

Settings: the saved open-weight and nanoGPT traces (candidates P, Q, S, with
each candidate's probability of every served token) and the saved top-20 API
logs (four candidates, replayed as in analyze_api.py). Inference only; no
new model calls. Writes results/final/ident_variants.json and a figure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).parent))
import analyze_api  # pylint: disable=g-import-not-at-top,wrong-import-position
import final_mc  # pylint: disable=g-import-not-at-top,wrong-import-position

OUT = Path("results/final")
FIGS = Path("results/figures")
ALPHA = 0.05
LAMBDAS = np.linspace(0.1, 1.0, 10)
VARIANTS = ("Bayes mixture", "Per-token mixture", "Plug-in",
            "Hedged plug-in", "Oracle")
COLORS = dict(zip(VARIANTS, ("#257de0", "#f47230", "#00b894", "#6a4ce2",
                             "#666666")))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
API_STEPS = 200
API_REPS = 300


def log_processes(own: np.ndarray, others: np.ndarray,
                  truth_idx: int | None) -> dict:
  """Log M_t(theta) per variant.

  Args:
    own: (n, T) log-probability of each served token under theta.
    others: (K, n, T) the same under the other candidates.
    truth_idx: index into ``others`` of the true model, or None when theta
      is the true model (the oracle is then undefined).

  Returns:
    Dict variant -> (n, T) log M_t(theta).
  """
  k = others.shape[0]
  cum_own = np.cumsum(own, -1)
  cum_oth = np.cumsum(others, -1)
  out = {"Bayes mixture": logsumexp(cum_oth, 0) - np.log(k) - cum_own,
         "Per-token mixture": np.cumsum(
             logsumexp(others, 0) - np.log(k) - own, -1)}
  # Plug-in: the other candidate with the largest likelihood through t - 1.
  prev = np.concatenate([np.zeros_like(cum_oth[:, :, :1]),
                         cum_oth[:, :, :-1]], -1)
  pick = np.argmax(prev, 0)
  step = np.take_along_axis(others, pick[None], 0)[0] - own
  step[:, 0] = logsumexp(others[:, :, 0], 0) - np.log(k) - own[:, 0]
  out["Plug-in"] = np.cumsum(step, -1)
  ratio = np.exp(np.clip(step, -50, 50))
  with np.errstate(divide="ignore"):  # lam = 1 and ratio 0 give log 0.
    hedged = np.stack([np.cumsum(np.log1p(lam * (ratio - 1)), -1)
                       for lam in LAMBDAS])
  out["Hedged plug-in"] = logsumexp(hedged, 0) - np.log(LAMBDAS.size)
  if truth_idx is not None:
    out["Oracle"] = cum_oth[truth_idx] - cum_own
  return out


def summarize(logs: list[np.ndarray], truth: int) -> dict:
  """Coverage and time to a single model from per-candidate log arrays.

  Args:
    logs: list over candidates of (n, T) log-probabilities of served tokens.
    truth: index of the true candidate.

  Returns:
    Dict variant -> summary with MCSE.
  """
  m = len(logs)
  alive = {v: [] for v in VARIANTS}
  for j in range(m):
    others = np.stack([logs[i] for i in range(m) if i != j])
    t_idx = None if j == truth else [i for i in range(m) if i != j].index(
        truth)
    procs = log_processes(logs[j], others, t_idx)
    for v in VARIANTS:
      if v in procs:
        a = np.maximum.accumulate(procs[v], -1) < np.log(1 / ALPHA)
      else:  # Oracle for the true model: never tested, always kept.
        a = np.ones_like(logs[j], bool)
      alive[v].append(a)
  res = {}
  for v in VARIANTS:
    a = np.stack(alive[v])
    single = a[truth] & (a.sum(0) == 1)
    first = np.where(single.any(1), single.argmax(1) + 1, np.inf)
    fin = first[np.isfinite(first)]
    res[v] = {"coverage": final_mc.prop_se(a[truth].all(1)),
              "identified": final_mc.prop_se(np.isfinite(first)),
              "time": final_mc.mean_se(fin) if fin.size else None,
              "median_time": float(np.median(first)),
              "times": first.tolist()}
  return res


def local_settings() -> dict:
  """Variants on nanoGPT, SmolLM2 and GPT-2 traces, truth P and truth Q."""
  res = {}
  for pair in final_mc.PAIRS:
    for run, truth in (("null", 0), ("alt", 1)):
      z = final_mc.load(pair, run)
      logs = [z["logp"], z["logq"], z["logs"]]
      res[f"{pair}_{run}"] = summarize(logs, truth)
  return res


def api_arrays(data: dict, truth: str, rng: np.random.Generator) -> list:
  """Replays calls from ``truth``; per candidate, own and others' logs.

  Each candidate is scored on its own top-20 buckets, so the returned
  structure is, per candidate m, (own (n, T), others (K, n, T)).
  """
  names = list(analyze_api.MODELS)
  own = {(m, k): analyze_api.bucket_probs(data[m][k]["ref"]) for m in names
         for k in range(analyze_api.N_CANARY)}
  pushed = {(m, o, k): analyze_api.bucket_probs(data[m][k]["ref"],
                                                data[o][k]["ref"])
            for m in names for o in names if o != m
            for k in range(analyze_api.N_CANARY)}
  n = API_REPS
  arr = {m: np.zeros((len(names), n, API_STEPS)) for m in names}
  for r in range(n):
    pools = {k: list(rng.permutation(data[truth][k]["stream"]))
             for k in range(analyze_api.N_CANARY)}
    for t in range(API_STEPS):
      k = int(rng.integers(analyze_api.N_CANARY))
      if not pools[k]:
        k = max(pools, key=lambda c: len(pools[c]))
      x = pools[k].pop()
      for m in names:
        p = own[(m, k)]
        b = x if x in p else "<other>"
        arr[m][0, r, t] = np.log(p[b])
        for i, o in enumerate([o for o in names if o != m], start=1):
          arr[m][i, r, t] = np.log(max(pushed[(m, o, k)][b], 1e-12))
  return [arr[m] for m in names]


def api_setting() -> dict:
  """Variants on the live API logs, one truth at a time."""
  data = analyze_api.prepare()
  names = list(analyze_api.MODELS)
  rng = np.random.default_rng(0)
  res = {}
  for ti, truth in enumerate(names):
    arrs = api_arrays(data, truth, rng)
    alive = {v: [] for v in VARIANTS}
    for j, a in enumerate(arrs):
      others_names = [o for o in names if o != names[j]]
      t_idx = None if j == ti else others_names.index(truth)
      procs = log_processes(a[0], a[1:], t_idx)
      for v in VARIANTS:
        if v in procs:
          alive[v].append(np.maximum.accumulate(procs[v], -1)
                          < np.log(1 / ALPHA))
        else:
          alive[v].append(np.ones_like(a[0], bool))
    out = {}
    for v in VARIANTS:
      a = np.stack(alive[v])
      single = a[ti] & (a.sum(0) == 1)
      first = np.where(single.any(1), single.argmax(1) + 1, np.inf)
      fin = first[np.isfinite(first)]
      out[v] = {"coverage": final_mc.prop_se(a[ti].all(1)),
                "identified": final_mc.prop_se(np.isfinite(first)),
                "time": final_mc.mean_se(fin) if fin.size else None,
                "median_time": float(np.median(first)),
                "times": first.tolist()}
    res[f"api_{truth}"] = out
  return res


def figure(res: dict) -> None:
  """Box plots of time to a single model, per setting and variant."""
  panels = (("nano_null", "nanoGPT"), ("smol_null", "SmolLM2"),
            ("gpt2_null", "GPT-2"), ("api_gpt-4o (11-20)", "API: 4o 11-20"))
  fig = make_subplots(rows=1, cols=len(panels), horizontal_spacing=0.07,
                      subplot_titles=[t for _, t in panels])
  for c, (key, _) in enumerate(panels, start=1):
    for v in VARIANTS:
      t = np.array(res[key][v]["times"], float)
      t = t[np.isfinite(t)]
      fig.add_box(y=t, name=v.replace(" ", "<br>", 1), marker_color=COLORS[v],
                  boxpoints=False, line=dict(width=2), showlegend=False,
                  row=1, col=c)
    fig.update_yaxes(type="log", gridcolor=GRID, row=1, col=c)
    fig.update_xaxes(showticklabels=False, row=1, col=c)
  for v in VARIANTS:
    fig.add_scatter(x=[None], y=[None], mode="markers", name=v,
                    marker=dict(color=COLORS[v], size=16, symbol="square"))
  fig.update_yaxes(title_text="Tokens Or Calls To One Model", row=1, col=1)
  fig.update_layout(width=1000, height=470, template="plotly_white",
                    font=dict(size=20, color=INK),
                    margin=dict(l=90, r=20, t=50, b=110),
                    legend=dict(orientation="h", x=0.5, xanchor="center",
                                y=-0.08, yanchor="top", font=dict(size=19)))
  fig.update_annotations(font=dict(size=21))
  fig.write_image(FIGS / "ident_variants.pdf")


TABLE_COLS = (("nano_null", "nanoGPT"), ("smol_null", "SmolLM2"),
              ("gpt2_null", "GPT-2"), ("api_gpt-4o (08-06)", "4o 08-06"),
              ("api_gpt-4o-mini", "4o-mini"), ("api_gpt-4o (11-20)", "4o 11-20"))
TABLE_ROWS = (("Oracle", "Oracle$^*$"),
              ("Bayes mixture", "Bayes mixture"),
              ("Plug-in", "Plug-in"),
              ("Hedged plug-in", "Hedged plug-in"),
              ("Per-token mixture", "Per-token mixture"))


def write_table(res: dict) -> None:
  """LaTeX rows: mean time to one model (MCSE); share identified if < 95%."""
  lines = []
  for key, label in TABLE_ROWS:
    cells = []
    for col, _ in TABLE_COLS:
      r = res[col][key]
      ident = r["identified"]["p"]
      cell = f"${r['time']['mean']:.1f}\\pm{r['time']['se']:.1f}$"
      if ident < 0.95:
        cell += f" ({100 * ident:.0f}\\%)"
      cells.append(cell)
    lines.append(label + " & " + " & ".join(cells) + r"\\")
  kept = []
  for col, _ in TABLE_COLS:
    c = res[col]["Bayes mixture"]["coverage"]
    # Lemma 1 guarantees coverage of at least 95%; red only if below by
    # more than 2 MCSE.
    colour = "\\bad" if c["p"] + 2 * c["se"] < 0.95 else "\\ok"
    kept.append(f"{colour}{{${100 * c['p']:.1f}\\pm{100 * c['se']:.1f}$}}")
  lines.insert(2, "\\quad kept (\\%, \\bnd{$\\ge95$}) & "
               + " & ".join(kept) + r"\\")
  runs = " / ".join(str(res[c]["Bayes mixture"]["coverage"]["n"])
                    for c, _ in TABLE_COLS)
  Path("results/tables/ident_variants.tex").write_text(
      "\n".join(lines) + "\n")
  Path("results/tables/ident_variants_runs.tex").write_text(
      "\\newcommand{\\GenIdentVariantRuns}{" + runs + "}\n")


def main() -> None:
  res = local_settings()
  res.update(api_setting())
  (OUT / "ident_variants.json").write_text(json.dumps(res, indent=1))
  for key, row in res.items():
    cells = []
    for v in VARIANTS:
      r = row[v]
      tm = r["time"]
      cells.append(f"{v[:10]}: {tm['mean']:.1f}±{tm['se']:.1f} "
                   f"id{r['identified']['p']:.2f} cov{r['coverage']['p']:.3f}"
                   if tm else f"{v[:10]}: none")
    print(f"{key:24s} n={row[VARIANTS[0]]['coverage']['n']}", " | ".join(cells))
  write_table(res)
  figure(res)


if __name__ == "__main__":
  main()
