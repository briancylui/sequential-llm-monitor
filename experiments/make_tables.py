"""Writes the LaTeX table bodies of the final report from saved results.

Reads results/final/{mc,api,vision}.json and writes one file per table to
results/tables/. Cells report a Monte Carlo mean with its MCSE as
"mean ± se", and the number of runs appears in every table.

Usage: python experiments/make_tables.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

RES = Path("results/final")
GEN = Path("results/tables")
PAIRS = ("nano", "smol", "gpt2")
A_MAIN = "10000"


def pm(d: dict | None, digits: int = 1) -> str:
  """Formats a mean with its MCSE."""
  if not d:
    return "--"
  return f"{d['mean']:.{digits}f}\\,$\\pm$\\,{d['se']:.{digits}f}"


def pct(d: dict, digits: int = 0) -> str:
  """Formats a proportion with its MCSE, in percent."""
  return (f"{100 * d['p']:.{digits}f}\\,$\\pm$\\,"
          f"{100 * d['se']:.{digits}f}\\%")


def delay_cell(s: dict) -> str:
  """Mean delay with MCSE; a dagger marks censoring by the horizon."""
  if s["detected"]["p"] == 0:
    return "none (0\\%)"
  cell = pm(s["delay"])
  if s["censored"]:
    share = 100 * s["detected"]["p"]
    shown = f"{share:.1f}" if share > 99 else f"{share:.0f}"
    cell += f"$^\\dagger$ ({shown}\\%)"
  return cell


def judge(mean: float, se: float, bound: float, upper: bool = True) -> str:
  """Colour macro for a result against a bound, allowing 2 MCSE of noise.

  \\ok (green) respects the bound, \\bad (red) violates it by more than
  2 MCSE; bounds and thresholds themselves are set with \\bnd (blue).
  """
  over = mean - 2 * se > bound if upper else mean + 2 * se < bound
  return "\\bad" if over else "\\ok"


MACROS: dict[str, str] = {}


def write(name: str, body: str) -> None:
  """Writes a table body, or records a short value as a LaTeX macro."""
  if "\n" not in body and "&" not in body:
    MACROS[name] = body.strip()
    return
  GEN.mkdir(parents=True, exist_ok=True)
  (GEN / f"{name}.tex").write_text(body.strip() + "\n")


def macro_name(name: str) -> str:
  """growth_runs -> \\GenGrowthRuns."""
  return "\\Gen" + "".join(w.capitalize() for w in name.split("_"))


def table_growth(mc: dict) -> None:
  """Growth rate g per token, measured on runs from Q."""
  d = mc["delays"]
  rows = [("$\\KL(q\\|p)$ (largest $g$)", None),
          ("$Q$ known", "Q Known e-SR"),
          ("$Q$ known, top-20", "Q Known, Top-20 e-SR"),
          ("$Q$ known, top-5", "Q Known, Top-5 e-SR"),
          ("$Q$ known, top-1", "Q Known, Top-1 e-SR"),
          ("Surrogate", "Surrogate e-SR"),
          ("Best single tilt", "Model-Free Tilt e-SR")]
  lines = []
  for label, key in rows:
    cells = []
    for p in PAIRS:
      if key is None:
        cells.append(f"\\bnd{{{pm(d[p]['kl'], 2)}}}")
        continue
      gr = d[p][key]["growth"]
      # Lemma 6(i): no e-value grows faster than KL(q || p).
      cells.append(f"{judge(gr['mean'], gr['se'], d[p]['kl']['mean'])}"
                   f"{{{pm(gr, 2)}}}")
    lines.append(f"{label} & " + " & ".join(cells) + r"\\")
  runs = " / ".join(str(d[p]["runs"]) for p in PAIRS)
  write("growth", "\n".join(lines))
  write("growth_runs", runs)


def table_delay(mc: dict) -> None:
  """Detection delay at A = 10^4 against first- and second-order values."""
  d = mc["delays"]
  so = json.loads((Path("results/final") / "second_order.json").read_text())
  rows = [("$Q$ known", "Q Known e-SR"),
          ("$Q$ known, top-20", "Q Known, Top-20 e-SR"),
          ("$Q$ known, top-5", "Q Known, Top-5 e-SR"),
          ("$Q$ known, top-1", "Q Known, Top-1 e-SR"),
          ("Surrogate", "Surrogate e-SR"),
          ("Model-free tilt", "Model-Free Tilt e-SR"),
          ("Gaussian CUSUM on surprisal$^\\ast$",
           "Gaussian CUSUM On Surprisal (Calibrated)"),
          ("Blocked $z$-test$^\\ast$", "Blocked z-Test, Bonferroni")]
  lines = []
  for label, key in rows:
    cells = []
    for p in PAIRS:
      s = d[p][key]
      fo = s.get("first_order")
      ref = so[p].get(key.removesuffix(" e-SR"), {})
      sec = ref.get("second_order")
      bound = (f" \\bnd{{[{fo:.0f}, {sec:.0f}]}}" if fo and sec
               else (" [--]" if "growth" in s else ""))
      cell = delay_cell(s)
      if sec and s["detected"]["p"] > 0:
        colour = judge(s["delay"]["mean"], s["delay"]["se"], sec)
        # A censored mean is a lower bound: only a violation is conclusive.
        if colour == "\\bad" or not s["censored"]:
          cell = f"{colour}{{{cell}}}"
      cells.append(cell + bound)
    lines.append(f"{label} & " + " & ".join(cells) + r"\\")
  write("delay", "\n".join(lines))
  write("delay_runs", " / ".join(str(d[p]["runs"]) for p in PAIRS))


def table_validity(mc: dict) -> None:
  """False-alarm probability within the horizon, A = 10^4."""
  v = mc["validity"]
  rows = [("$Q$ known, e-SR", "Q Known e-SR"),
          ("$Q$ known, e-CUSUM", "Q Known e-CUSUM"),
          ("Surrogate, e-SR", "Surrogate e-SR"),
          ("Model-free tilt, e-SR", "Model-Free Tilt e-SR"),
          ("Naive i.i.d.\\ unigram (not valid)", "Naive I.I.D. Unigram e-SR")]
  lines = []
  for label, key in rows:
    cells = []
    for p in PAIRS:
      c, bound = v[p][key][A_MAIN], v[p]["bound"][A_MAIN]
      cells.append(f"{judge(c['p'], c['se'], bound)}{{{pct(c, 1)}}}")
    lines.append(f"{label} & " + " & ".join(cells) + r"\\")
  lines.append(r"\midrule \bnd{Bound $m/A$} & " + " & ".join(
      f"\\bnd{{{100 * v[p]['bound'][A_MAIN]:.0f}\\%}}" for p in PAIRS)
               + r"\\")
  write("validity", "\n".join(lines))
  write("validity_runs", " / ".join(
      f"{v[p]['runs']}" for p in PAIRS))
  write("validity_m", " / ".join(f"{v[p]['m']}" for p in PAIRS))


def table_srcusum(mc: dict) -> None:
  """e-SR against e-CUSUM after a mid-stream switch."""
  r = mc["sr_vs_cusum"]
  lines = []
  for name, label in (("Q Known", "$Q$ known"), ("Surrogate", "Surrogate"),
                      ("Model-Free Tilt", "Model-free tilt")):
    cells = []
    for kind in ("e-SR", "e-CUSUM"):
      row = r["nano"][f"{name} {kind}"]
      cells += [pm(row["1000"]["delay"]), pct(row["1000"]["null_alarm_by_m"]),
                pm(row["matched"]["delay"])]
    lines.append(f"{label} & " + " & ".join(cells) + r"\\")
  write("srcusum", "\n".join(lines))
  write("srcusum_runs", f"{r['nano']['runs']} / {r['nano']['null_runs']}")


def table_ident(mc: dict, api: dict) -> None:
  """Coverage and time to a single model, no change."""
  idn = mc["identification"]
  names = {"nano": "nanoGPT", "smol": "SmolLM2", "gpt2": "GPT-2"}
  lines = []
  for p in PAIRS:
    a, b = idn[f"{p}_null"], idn[f"{p}_alt"]
    lines.append(f"{names[p]} & {a['coverage']['n']} / {b['coverage']['n']}"
                 f" & {pct(a['coverage'], 1)} & {pm(a['time'])}"
                 f" & {pct(b['coverage'], 1)} & {pm(b['time'])}" + r"\\")
  write("ident", "\n".join(lines))


def table_unify(mc: dict) -> None:
  """Identify-then-detect against detectors that know more, A = 10^4."""
  u = mc["unify"]
  rows = [("Oracle: $P$ and $Q$ known", "Oracle"),
          ("$P$ known, $Q\\in\\{Q,S\\}$ unknown", "P Known"),
          ("$P$ unknown in $\\{P,Q,S\\}$ (Theorem~\\ref{thm:unify})",
           "P Unknown"),
          ("Minimum of e-SR over candidates", "Infimum")]
  lines = []
  for label, key in rows:
    cells = []
    for p in PAIRS:
      s = u[p][key]
      cells.append(delay_cell(s) + f"; {100 * s['early']['p']:.0f}\\%")
    lines.append(f"{label} & " + " & ".join(cells) + r"\\")
  lines.append(r"\midrule Reference identified before the switch & "
               + " & ".join(pct(u[p]["identified_before_switch"])
                            for p in PAIRS) + r"\\")
  cells = []
  for p in PAIRS:
    c = u[p]["null_alarm_by_m"]
    cells.append(f"{judge(c['p'], c['se'], u[p]['bound'])}{{{pct(c, 1)}}} "
                 f"\\bnd{{({100 * u[p]['bound']:.1f}\\%)}}")
  lines.append(r"Null alarms by $m$ (\bnd{bound $\alpha+m/A$}) & "
               + " & ".join(cells) + r"\\")
  write("unify", "\n".join(lines))
  write("unify_runs", " / ".join(
      f"{u[p]['runs']}" for p in PAIRS))
  write("unify_null_runs", " / ".join(
      f"{u[p]['null_runs']}" for p in PAIRS))


def table_api(api: dict) -> None:
  """Live APIs: mean calls from switch to alarm (e-SR, A = 1000)."""
  surrogate = {"Version Update": "4o-mini", "Cheaper Model": "4o (11-20)",
               "Open-Weight Swap": "4o (08-06)"}
  scenario = {"Version Update": "Version update (4o 08-06 $\\to$ 11-20)",
              "Cheaper Model": "Cheaper model (4o $\\to$ 4o-mini)",
              "Open-Weight Swap": "Open-weight swap (4o-mini $\\to$ Llama)"}
  lines = []
  for lab, summ in api["detection"].items():
    cells = []
    for key in ("Q Known SR", "Surrogate SR", "Model-Free SR"):
      c = summ[key]["1000"]
      if c["detected"] == 0:
        cells.append("none (0\\%)")
        continue
      cell = f"{c['mean_delay']:.1f}\\,$\\pm$\\,{c['se_delay']:.1f}"
      if c["detected"] < 1:
        cell += f"$^\\dagger$ ({100 * c['detected']:.0f}\\%)"
      cells.append(cell)
    lines.append(f"{scenario[lab]} & {surrogate[lab]} & "
                 + " & ".join(cells) + r"\\")
  write("api", "\n".join(lines))


def table_vision(vis: dict) -> None:
  """Simulated image streams (thought experiment), A = 10^4."""
  lines = []
  for det, label in (("Q Known", "$Q$ known"), ("Surrogate", "Surrogate"),
                     ("Model-Free", "Model-free tilt")):
    cells = []
    for kind in ("SR", "CUSUM"):
      row = vis["detectors"][det][kind]
      cell = f"{row['mean_10000']:.0f}\\,$\\pm$\\,{row['se_10000']:.0f}"
      cell += f" [{row['median_10000']:.0f}]"
      if row["detected_10000"] < 0.995:
        cell += f" ({100 * row['detected_10000']:.0f}\\%)"
      fa = (f"{100 * row['false_10000']:.1f}\\,$\\pm$\\,"
            f"{100 * row['false_se_10000']:.1f}\\%")
      cells += [cell, fa]
    lines.append(f"{label} & " + " & ".join(cells) + r"\\")
  write("vision", "\n".join(lines))


def main() -> None:
  mc = json.loads((RES / "mc.json").read_text())
  api = json.loads((RES / "api.json").read_text())
  vis = json.loads((RES / "vision.json").read_text())
  table_growth(mc)
  table_delay(mc)
  table_validity(mc)
  table_srcusum(mc)
  table_ident(mc, api)
  table_unify(mc)
  table_api(api)
  table_vision(vis)
  assert math.isfinite(mc["delays"]["nano"]["kl"]["mean"])
  (GEN / "macros.tex").write_text("".join(
      f"\\newcommand{{{macro_name(k)}}}{{{v}}}\n"
      for k, v in sorted(MACROS.items())))
  print(sorted(p.name for p in GEN.iterdir()))


if __name__ == "__main__":
  main()
