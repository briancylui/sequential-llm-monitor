"""Live-API analysis: first-token canaries with top-20 log-probabilities.

Each call sends a fixed canary prompt and samples one token at temperature 1.
The first token has no history, so calls are i.i.d. given the served model,
and the API's top-20 log-probabilities give that model's first-token law on
20 strings plus an "other" bucket. The first REF_CALLS calls per model and
canary form a reference law; later calls form the streams.

Writes results/final/api.json and results/final/figures/api.{pdf,png}.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modelwatch import detectors

API = Path("data/api")
OUT = Path("results/final")
REF_CALLS = 20
N_CANARY = 12
MODELS = {"gpt-4o (08-06)": "openai_gpt-4o-2024-08-06",
          "gpt-4o (11-20)": "openai_gpt-4o-2024-11-20",
          "gpt-4o-mini": "openai_gpt-4o-mini",
          "Llama-3.1-8B": "meta-llama_llama-3.1-8b-instruct"}
SWITCHES = (("gpt-4o (08-06)", "gpt-4o (11-20)", "gpt-4o-mini",
             "Version Update"),
            ("gpt-4o (08-06)", "gpt-4o-mini", "gpt-4o (11-20)",
             "Cheaper Model"),
            ("gpt-4o-mini", "Llama-3.1-8B", "gpt-4o (08-06)",
             "Open-Weight Swap"))
TILT = (-0.5, -0.25, 0.25, 0.5)
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(stem: str) -> list[dict]:
  recs = [json.loads(x) for x in (API / f"{stem}_logprob.jsonl")
          .read_text().splitlines()]
  return [r for r in recs if "error" not in r and r.get("top")
          and r.get("tokens")]


def law(dicts: list[dict]) -> dict:
  """Median log-probability per string over calls (missing = call floor)."""
  keys = sorted({k for d in dicts for k in d})
  mat = np.array([[d.get(k, min(d.values())) for k in keys] for d in dicts])
  return dict(zip(keys, np.median(mat, axis=0)))


def bucket_probs(ref: dict, other_law: dict | None = None) -> dict:
  """Law on ref's top-20 strings plus "<other>".

  With ``other_law`` given, returns that law pushed onto ref's buckets:
  strings outside other_law's top-20 get mass 0, so the result is still a
  probability law (a valid guess for the numerator of an e-factor).
  """
  top = sorted(ref, key=ref.get, reverse=True)[:20]
  src = ref if other_law is None else other_law
  probs = {k: float(np.exp(src[k])) if k in src else 0.0 for k in top}
  probs["<other>"] = max(1e-6, 1.0 - sum(probs.values()))
  total = sum(probs.values())
  return {k: v / total for k, v in probs.items()}


def tv(a: dict, b: dict) -> float:
  keys = set(a) | set(b)
  return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def prepare() -> dict:
  """Reference laws and stream calls per model and canary."""
  data = {}
  for name, stem in MODELS.items():
    recs = load(stem)
    per = {}
    for k in range(N_CANARY):
      calls = sorted([r for r in recs if r["canary"] == k],
                     key=lambda r: r["rep"])
      ref = law([c["top"][0] for c in calls[:REF_CALLS]])
      per[k] = {"ref": ref, "stream": [c["tokens"][0]
                                       for c in calls[REF_CALLS:]],
                "calls": [c["top"][0] for c in calls[REF_CALLS:]],
                "fingerprints": [c.get("fingerprint") for c in calls]}
    data[name] = per
  return data


def factor(x: str, p: dict, q: dict) -> float:
  b = x if x in p else "<other>"
  return float(np.log(max(q[b], 1e-12)) - np.log(p[b]))


def tilt_factors(x: str, p: dict) -> list[float]:
  b = x if x in p else "<other>"
  vals = np.array(list(p.values()))
  return [beta * np.log(p[b]) - np.log((vals ** (1 + beta)).sum())
          for beta in TILT]


def stream_factors(data: dict, pre: str, post: str, sur: str, nu: int,
                   rng: np.random.Generator, length: int) -> dict:
  """One monitoring stream: canaries in random order, switch after nu calls."""
  laws = {k: {"p": bucket_probs(data[pre][k]["ref"]),
              "q": bucket_probs(data[pre][k]["ref"], data[post][k]["ref"]),
              "s": bucket_probs(data[pre][k]["ref"], data[sur][k]["ref"])}
          for k in range(N_CANARY)}
  pools = {m: {k: list(rng.permutation(data[m][k]["stream"]))
               for k in range(N_CANARY)} for m in (pre, post)}
  out = {"Q Known": [], "Surrogate": [], "Model-Free": []}
  for t in range(length):
    k = int(rng.integers(N_CANARY))
    src = pre if t < nu else post
    if not pools[src][k]:
      break
    x = pools[src][k].pop()
    lw = laws[k]
    out["Q Known"].append(factor(x, lw["p"], lw["q"]))
    out["Surrogate"].append(factor(x, lw["p"], lw["s"]))
    out["Model-Free"].append(tilt_factors(x, lw["p"]))
  return out


def first_cross(path: np.ndarray, c: float) -> float:
  hit = np.flatnonzero(path >= np.log(c))
  return float(hit[0] + 1) if hit.size else np.inf


def run(reps: int = 300) -> dict:
  """Honest noise, identification, and change detection on live calls."""
  data = prepare()
  res = {"models": list(MODELS), "calls": {m: sum(len(data[m][k]["stream"])
                                                  + REF_CALLS
                                                  for k in range(N_CANARY))
                                           for m in MODELS}}
  # Honest noise: each call's top-20 law against its own model's reference.
  noise, between = {}, {}
  for m in MODELS:
    vals = []
    for k in range(N_CANARY):
      ref = bucket_probs(data[m][k]["ref"])
      vals += [tv(bucket_probs(data[m][k]["ref"], c), ref)
               for c in data[m][k]["calls"]]
    noise[m] = {"median": float(np.median(vals)),
                "q90": float(np.quantile(vals, 0.9)),
                "max": float(np.max(vals))}
    between[m] = {o: float(np.median([tv(bucket_probs(data[m][k]["ref"]),
                                         bucket_probs(data[m][k]["ref"],
                                                      data[o][k]["ref"]))
                                      for k in range(N_CANARY)]))
                  for o in MODELS if o != m}
    res[f"fingerprints_{m}"] = len({f for k in range(N_CANARY)
                                    for f in data[m][k]["fingerprints"]})
  res["noise_tv"], res["between_tv"] = noise, between
  # Identification: confidence set over the four candidates.
  alpha = 0.05
  ident = {}
  rng = np.random.default_rng(0)
  own = {(m, k): bucket_probs(data[m][k]["ref"]) for m in MODELS
         for k in range(N_CANARY)}
  mixes = {(m, k): [bucket_probs(data[m][k]["ref"], data[o][k]["ref"])
                    for o in MODELS if o != m]
           for m in MODELS for k in range(N_CANARY)}
  for truth in MODELS:
    n_single, cover, times = 0, 0, []
    for _ in range(reps):
      pools = {k: list(rng.permutation(data[truth][k]["stream"]))
               for k in range(N_CANARY)}
      # Bayes mixture: average over the other candidates of their
      # likelihood ratios against m (each scored on m's buckets).
      log_own = {m: 0.0 for m in MODELS}
      log_oth = {m: np.zeros(len(MODELS) - 1) for m in MODELS}
      alive = {m: True for m in MODELS}
      t_single = np.inf
      for t in range(200):
        k = int(rng.integers(N_CANARY))
        if not pools[k]:
          break
        x = pools[k].pop()
        for m in MODELS:
          p = own[(m, k)]
          b = x if x in p else "<other>"
          log_own[m] += np.log(p[b])
          log_oth[m] += np.log([max(o[b], 1e-12) for o in mixes[(m, k)]])
          log_m = (np.logaddexp.reduce(log_oth[m])
                   - np.log(len(MODELS) - 1) - log_own[m])
          if log_m >= np.log(1 / alpha):
            alive[m] = False
        if alive[truth] and sum(alive.values()) == 1 and t_single == np.inf:
          t_single = t + 1
      cover += alive[truth]
      times.append(t_single)
    cov = cover / reps
    ident[truth] = {"coverage": cov,
                    "coverage_se": float(np.sqrt(cov * (1 - cov) / reps)),
                    "mean_calls_to_singleton": float(np.mean(
                        [x for x in times if np.isfinite(x)] or [np.nan])),
                    "se_calls_to_singleton": float(np.std(
                        [x for x in times if np.isfinite(x)] or [np.nan],
                        ddof=1) / np.sqrt(max(1, np.isfinite(times).sum()))),
                    "median_calls_to_singleton": float(np.median(times)),
                    "identified_within_200": float(np.isfinite(times).mean())}
  res["identification"] = ident
  # Change detection.
  nu, length = 120, 400
  det = {}
  for pre, post, sur, label in SWITCHES:
    rows = {}
    for kind in ("SR", "CUSUM"):
      for name in ("Q Known", "Surrogate", "Model-Free"):
        rows[f"{name} {kind}"] = {"null": [], "chg": []}
    for r in range(reps):
      for mode, switch in (("null", 10**9), ("chg", nu)):
        f = stream_factors(data, pre, post if mode == "chg" else pre, sur,
                           switch, np.random.default_rng(r + 7 * (mode == "chg")),
                           length)
        for name, vals in f.items():
          arr = np.array(vals)
          if arr.ndim == 2:
            sr = detectors.mixture_sr_path(arr.T[:, None, :])[0]
            cu = (np.max([detectors.cusum_path(a[None, :])[0]
                          for a in arr.T], axis=0) - np.log(len(TILT)))
          else:
            sr = detectors.sr_path(arr[None, :])[0]
            cu = detectors.cusum_path(arr[None, :])[0]
          for kind, path in (("SR", sr), ("CUSUM", cu)):
            rows[f"{name} {kind}"][mode].append(path)
    summary = {}
    for key, v in rows.items():
      s = {}
      for c in (100, 1000):
        t_null = np.array([first_cross(p, c) for p in v["null"]])
        t_chg = np.array([first_cross(p, c) for p in v["chg"]])
        after = t_chg[t_chg > nu] - nu
        # Delay censored at the end of the stream (a lower bound if censored).
        cens = np.minimum(after, length - nu)
        fa = float(np.mean(t_null <= nu))
        det_share = float(np.isfinite(after).mean())
        s[str(c)] = {"false_by_nu": fa,
                     "false_se": float(np.sqrt(fa * (1 - fa) / reps)),
                     "mean_delay": float(cens.mean()),
                     "se_delay": float(cens.std(ddof=1) / np.sqrt(cens.size)),
                     "detected_se": float(np.sqrt(
                         det_share * (1 - det_share) / cens.size)),
                     "runs": int(cens.size),
                     "bound": nu / c,
                     "median_delay": float(np.median(after)),
                     "detected": float(np.isfinite(after).mean()),
                     "delays": [float(x) if np.isfinite(x) else None
                                for x in after]}
      summary[key] = s
    det[label] = summary
  res["detection"] = det
  res["nu"] = nu
  return res



def ramp(v: float, lo: float, hi: float) -> str:
  """Sequential blue: light for small values, dark for large ones."""
  a = np.array([0xcf, 0xe1, 0xf7]) / 255
  b = np.array([0x0b, 0x3d, 0x91]) / 255
  w = float(np.clip((v - lo) / (hi - lo), 0, 1)) if hi > lo else 1.0
  r, g, bl = (255 * (a + w * (b - a))).round().astype(int)
  return f"#{r:02x}{g:02x}{bl:02x}"

def figure(res: dict) -> None:
  """Honest noise vs model differences, identification, and delays."""
  fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.13,
                      column_widths=[0.3, 0.27, 0.43],
                      subplot_titles=("Noise vs Model Gap",
                                      "Identified ≤ 200 Calls",
                                      "Delay (A = 1000)"))
  ref = "gpt-4o (08-06)"
  short = {"gpt-4o (08-06)": "4o 08-06", "gpt-4o (11-20)": "4o 11-20",
           "gpt-4o-mini": "4o-mini", "Llama-3.1-8B": "Llama 8B"}
  names = ["Noise (Q90)"] + [short[o] for o in res["between_tv"][ref]]
  vals = [res["noise_tv"][ref]["q90"]] + list(res["between_tv"][ref].values())
  fig.add_bar(x=names, y=vals,
              marker=dict(color=[INK2] + [ramp(v, 0, 1) for v in vals[1:]]),
              text=[f"{v:.2f}" for v in vals], textposition="outside",
              cliponaxis=False,
              showlegend=False, row=1, col=1)
  fig.update_yaxes(title_text="TV From 4o 08-06", title_standoff=4, range=[0, 1.05],
                   row=1, col=1)
  fig.update_xaxes(tickangle=-45, row=1, col=1)
  idn = res["identification"]
  fig.add_bar(x=[short[m] for m in idn], y=[100 * idn[m]["identified_within_200"]
                              for m in idn],
              marker=dict(color=[ramp(idn[m]["identified_within_200"], 0, 1)
                                 for m in idn]),
              text=[f"{100 * idn[m]['identified_within_200']:.0f}"
                    for m in idn], textposition="outside", cliponaxis=False,
              showlegend=False, row=1, col=2)
  fig.update_yaxes(title_text="Runs (%)", title_standoff=4, range=[0, 115], row=1, col=2)
  fig.update_xaxes(tickangle=-45, row=1, col=2)
  colors = {"Q Known SR": BLUE, "Surrogate SR": ORANGE,
            "Model-Free SR": AQUA}
  for key, col in colors.items():
    xs, ys = [], []
    for label, summ in res["detection"].items():
      d = [v for v in summ[key]["1000"]["delays"] if v is not None]
      xs += [label] * len(d)
      ys += d
    xs = [x.replace("Open-Weight ", "Open-<br>Weight ").replace(" ", "<br>")
          for x in xs]
    # Violin of log10 calls, so the density is estimated on the log axis.
    fig.add_violin(x=xs, y=np.log10(np.maximum(ys, 1)),
                   name=key.replace(" SR", ""), legendgroup=key,
                   line=dict(color=col, width=1.5), fillcolor=col,
                   opacity=0.6, points=False, spanmode="hard",
                   box=dict(visible=True, width=0.3, fillcolor="white",
                            line=dict(color=INK, width=1)),
                   row=1, col=3)
  fig.update_layout(violinmode="group", violingap=0.15,
                    violingroupgap=0.05)
  fig.update_xaxes(tickangle=0, tickfont=dict(size=22), row=1, col=3)
  ticks = [1, 3, 10, 30, 100, 300]
  fig.update_yaxes(title_text="Calls", title_standoff=4, row=1, col=3,
                   tickvals=np.log10(ticks).tolist(),
                   ticktext=[str(v) for v in ticks],
                   range=[-0.05, float(np.log10(450))])
  fig.update_layout(
      template="plotly_white", width=1000, height=610,
      font=dict(family="Helvetica, Arial, sans-serif", size=27, color=INK),
      margin=dict(l=90, r=20, t=60, b=130),
      legend=dict(orientation="h", y=-0.4, x=0.5, xanchor="center",
                  font=dict(size=26)))
  fig.update_annotations(font=dict(size=27))
  fig.update_xaxes(gridcolor=GRID, linecolor=INK2)
  fig.update_yaxes(gridcolor=GRID, linecolor=INK2)
  fig.write_image(OUT / "figures" / "api.pdf")
  fig.write_image(OUT / "figures" / "api.png", scale=2)


def second_order(a: float = 1000.0) -> dict:
  """Growth, variance and first- and second-order delays per e-value.

  Post-change calls are i.i.d. (canary drawn uniformly, then a call), so g
  and v are the mean and variance of the log factor over the post-change
  pool, and the second-order value log A / g + v / g^2 + 1 is the e-SR and
  e-CUSUM delay bound for i.i.d. increments (STATS 323, Lecture 9). The
  model-free tilt uses its best arm.
  """
  data = prepare()
  out = {}
  for pre, post, sur, label in SWITCHES:
    vals = {"Q Known": [], "Surrogate": [], "Model-Free": []}
    for k in range(N_CANARY):
      p = bucket_probs(data[pre][k]["ref"])
      q = bucket_probs(data[pre][k]["ref"], data[post][k]["ref"])
      sl = bucket_probs(data[pre][k]["ref"], data[sur][k]["ref"])
      calls = data[post][k]["stream"]
      w = 1 / (N_CANARY * len(calls))
      for x in calls:
        vals["Q Known"].append((w, factor(x, p, q)))
        vals["Surrogate"].append((w, factor(x, p, sl)))
        vals["Model-Free"].append((w, tilt_factors(x, p)))
    row = {}
    for name, pairs in vals.items():
      wts = np.array([w for w, _ in pairs])
      f = np.array([v for _, v in pairs], float)
      if f.ndim == 2:
        f = f[:, int(np.argmax(wts @ f))]
      g = float(wts @ f)
      v = float(wts @ (f - g) ** 2)
      r = {"g": g, "v": v}
      if g > 0:
        r["first_order"] = float(np.log(a) / g)
        r["second_order"] = float(np.log(a) / g + v / g**2 + 1)
      row[name] = r
    out[label] = row
  # Call-to-call noise in the same unit: KL from each call's top-20 law to
  # its own model's reference, on the reference's buckets.
  noise = {}
  for m in MODELS:
    vals = []
    for k in range(N_CANARY):
      ref = bucket_probs(data[m][k]["ref"])
      for c in data[m][k]["calls"]:
        law = bucket_probs(data[m][k]["ref"], c)
        vals.append(sum(v * np.log(v / max(ref[b], 1e-12))
                        for b, v in law.items() if v > 0))
    noise[m] = {"median": float(np.median(vals)),
                "q90": float(np.quantile(vals, 0.9)),
                "max": float(np.max(vals))}
  out["noise_kl"] = noise
  return out


def main() -> None:
  """Runs the analysis and writes numbers and the figure."""
  (OUT / "figures").mkdir(parents=True, exist_ok=True)
  res = run()
  figure(res)
  slim = json.loads(json.dumps(res))
  for summ in slim["detection"].values():
    for v in summ.values():
      for c in v.values():
        c.pop("delays")
  (OUT / "api.json").write_text(json.dumps(slim, indent=1))
  print(json.dumps(slim, indent=1)[:6000])


if __name__ == "__main__":
  main()
