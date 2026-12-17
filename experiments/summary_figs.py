"""Summary figures for the experiments section of the final report.

Draws the identification and change-detection results that the appendix
tables report in full, so that each result can be read against its
theoretical bound or threshold at a glance:

  ident_summary.pdf   time to a single model by bet, and coverage against
                      the guarantee 1 - alpha (Lemma 1);
  detect_summary.pdf  false alarms against the bound m / A (Theorem 3),
                      delay against the first-order value log A / g, and
                      the unknown-reference rules (Theorem 10).

Colours follow the tables: blue for a bound or threshold, green for a result
that respects it and red for one that violates it by more than 2 MCSE.
Reads results/final/{mc,ident_variants}.json; writes results/figures/*.pdf.

Usage: python experiments/summary_figs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

RES = Path("results/final")
FIG = Path("results/figures")
A_MAIN = "10000"
INK, INK2, GRID = "#191919", "#666666", "#e9e9e9"
BOUND = "#1F3A93"  # Dashed bound or threshold.
PASS, FAIL = "rgba(26,127,60,0.10)", "rgba(192,57,43,0.10)"
BAND = "rgba(31,58,147,0.07)"
OURS = "rgba(224,161,0,0.22)"  # Highlight for our rule.
# One colour per setting, shared by both figures; no greens or reds, which
# mark the pass and fail regions.
LOCAL = (("nano", "nanoGPT", "#E69F00", "circle"),
         ("smol", "SmolLM2", "#CC79A7", "square"),
         ("gpt2", "GPT-2", "#7F3C8D", "diamond"))
REMOTE = (("api_gpt-4o (08-06)", "4o 08-06", "#56B4E9", "circle"),
          ("api_gpt-4o-mini", "4o-mini", "#8C6D31", "square"),
          ("api_gpt-4o (11-20)", "4o 11-20", "#4D4D4D", "diamond"))
FONT = {"family": "Helvetica, Arial, sans-serif", "size": 23, "color": INK}


def style(fig: go.Figure, width: int, height: int) -> None:
  fig.update_layout(
      template="plotly_white", width=width, height=height, font=FONT,
      margin={"l": 10, "r": 30, "t": 45, "b": 10},
      plot_bgcolor="white",
      legend={"orientation": "h", "x": 0.5, "xanchor": "center",
              "y": -0.3, "yanchor": "top", "font": {"size": 21},
              "itemsizing": "constant"})
  fig.update_xaxes(gridcolor=GRID, linecolor=INK2, zeroline=False,
                   ticks="outside", tickcolor=INK2)
  fig.update_yaxes(gridcolor=GRID, linecolor=INK2, zeroline=False,
                   showgrid=False)
  for ann in fig.layout.annotations[:3]:  # Subplot titles.
    ann.font = {"size": 24, "color": INK}


def dot(fig, x, y, colour, symbol, se=None, hollow=False, row=1, col=1,
        horizontal=True):
  """One estimate with a 2-MCSE bar; hollow marks a censored mean."""
  err = None if se is None else {"type": "data", "array": [2 * se],
                                 "color": colour, "thickness": 2,
                                 "width": 4}
  fig.add_scatter(
      x=[x], y=[y], mode="markers", showlegend=False,
      error_x=err if horizontal else None,
      error_y=None if horizontal else err,
      marker={"symbol": symbol + ("-open" if hollow else ""), "size": 14,
              "color": "white" if not hollow else colour,
              "line": {"width": 2.5, "color": colour}} if hollow else
      {"symbol": symbol, "size": 14, "color": colour,
       "line": {"width": 1.5, "color": "white"}},
      row=row, col=col)


def legend(fig, settings, bound_label) -> None:
  for _, name, colour, symbol in settings:
    fig.add_scatter(x=[None], y=[None], mode="markers", name=name,
                    marker={"symbol": symbol, "size": 14, "color": colour})
  fig.add_scatter(x=[None], y=[None], mode="lines", name=bound_label,
                  line={"color": BOUND, "width": 3, "dash": "dash"})


def ident_figure() -> None:
  res = json.loads((RES / "ident_variants.json").read_text())
  bets = (("Oracle", "Oracle*"), ("Bayes mixture", "Bayes Mixture"),
          ("Plug-in", "Plug-In"), ("Hedged plug-in", "Hedged Plug-In"),
          ("Per-token mixture", "Per-Token Mix."))
  local = tuple((f"{k}_null", n, c, s) for k, n, c, s in LOCAL)
  fig = make_subplots(rows=1, cols=3, column_widths=[0.34, 0.34, 0.32],
                      horizontal_spacing=0.05, shared_yaxes=False,
                      subplot_titles=("Local Models",
                                      "Remote APIs",
                                      "Coverage, Bayes Mixture"))
  for col, settings in ((1, local), (2, REMOTE)):
    offsets = np.linspace(-0.22, 0.22, len(settings))
    fig.add_hrect(y0=0.5, y1=1.5, fillcolor=BAND, line_width=0,
                  row=1, col=col, exclude_empty_subplots=False)
    for k, (key, _, colour, symbol) in enumerate(settings):
      for j, (bet, _) in enumerate(bets):
        r = res[key][bet]
        low = r["identified"]["p"] < 0.5
        dot(fig, r["time"]["mean"], j + offsets[k], colour, symbol,
            r["time"]["se"], hollow=low, col=col)
        if low:
          # Place the label beyond the whisker so they never overlap.
          right = k == 0
          end = r["time"]["mean"] + (2 if right else -2) * r["time"]["se"]
          fig.add_annotation(
              x=np.log10(end), y=j + offsets[k],
              text=f"{100 * r['identified']['p']:.0f}% found",
              showarrow=False, xanchor="left" if right else "right",
              xshift=6 if right else -6,
              font={"size": 17, "color": colour}, row=1, col=col)
    fig.update_xaxes(type="log", tickvals=[3, 10, 30, 100],
                     range=[np.log10(2.5), np.log10(110)],
                     title_text="Time to Identification ("
                     + ("Tokens" if col == 1 else "Calls") + ")",
                     title_font={"size": 21}, row=1, col=col)
    fig.update_yaxes(tickvals=list(range(len(bets))),
                     ticktext=[n for _, n in bets] if col == 1 else
                     [""] * len(bets), range=[4.6, -0.6], row=1, col=col)
  # Coverage: pass region at or above the guarantee.
  rows = local + REMOTE
  fig.add_vrect(x0=95, x1=101.5, fillcolor=PASS, line_width=0, row=1, col=3, exclude_empty_subplots=False)
  fig.add_vrect(x0=90, x1=95, fillcolor=FAIL, line_width=0, row=1, col=3, exclude_empty_subplots=False)
  for k, (key, name, colour, symbol) in enumerate(rows):
    c = res[key]["Bayes mixture"]["coverage"]
    dot(fig, 100 * c["p"], k, colour, symbol, 100 * c["se"], col=3)
  fig.add_vline(x=95, line={"color": BOUND, "width": 3, "dash": "dash"},
                row=1, col=3)
  fig.update_xaxes(range=[90, 101.5], tickvals=[90, 95, 100],
                   title_text="Runs Keeping the Truth (%)",
                   title_font={"size": 21}, row=1, col=3)
  fig.update_yaxes(tickvals=list(range(len(rows))),
                   ticktext=[n for _, n, _, _ in rows], side="right",
                   range=[5.6, -0.6], row=1, col=3)
  legend(fig, local + REMOTE, "Guarantee 1 − α")
  style(fig, 1150, 480)
  fig.write_image(FIG / "ident_summary.pdf")


def detect_figure() -> None:
  mc = json.loads((RES / "mc.json").read_text())
  v, d, u = mc["validity"], mc["delays"], mc["unify"]
  fig = make_subplots(rows=1, cols=3, column_widths=[0.36, 0.3, 0.34],
                      horizontal_spacing=0.13, subplot_titles=(
                          "False Alarms ÷ Bound",
                          "Delay vs Second Order",
                          "Unknown Reference"))
  detectors = (("Q Known e-SR", "Q Known, e-SR"),
               ("Q Known e-CUSUM", "Q Known, e-CUSUM"),
               ("Surrogate e-SR", "Surrogate, e-SR"),
               ("Model-Free Tilt e-SR", "Model-Free Tilt"),
               ("Naive I.I.D. Unigram e-SR", "Naive Unigram"))
  cap = 1.6
  offsets = (-0.22, 0.0, 0.22)
  fig.add_vrect(x0=0, x1=1, fillcolor=PASS, line_width=0, row=1, col=1, exclude_empty_subplots=False)
  fig.add_vrect(x0=1, x1=cap + 0.08, fillcolor=FAIL, line_width=0,
                row=1, col=1, exclude_empty_subplots=False)
  fig.add_hrect(y0=4.5, y1=5.5, fillcolor=OURS, line_width=0,
                row=1, col=1, exclude_empty_subplots=False)
  capped = []
  for (p, _, colour, symbol), off in zip(LOCAL, offsets):
    bound = v[p]["bound"][A_MAIN]
    for j, (key, _) in enumerate(detectors):
      c = v[p][key][A_MAIN]
      ratio = c["p"] / bound
      if ratio > cap:
        capped.append(ratio)
        fig.add_annotation(x=cap, y=j + off, ax=-26, ay=0, text="",
                           showarrow=True, arrowhead=2, arrowsize=1.2,
                           arrowwidth=2.5, arrowcolor=colour, row=1, col=1)
        continue
      dot(fig, ratio, j + off, colour, symbol, c["se"] / bound, col=1)
    c = u[p]["null_alarm_by_m"]
    dot(fig, c["p"] / u[p]["bound"], len(detectors) + off, colour, symbol,
        c["se"] / u[p]["bound"], col=1)
  if capped:
    fig.add_annotation(x=cap + 0.06, y=3.62, text=(
        f"{min(capped):.0f}–{max(capped):.0f}×"), showarrow=False,
                       xanchor="right",
                       font={"size": 19, "color": "#C0392B"}, row=1, col=1)
  fig.add_vline(x=1, line={"color": BOUND, "width": 3, "dash": "dash"},
                row=1, col=1)
  fig.update_xaxes(range=[0, cap + 0.08], tickvals=[0, 0.5, 1, 1.5],
                   title_text="Rate ÷ Bound", title_font={"size": 21},
                   row=1, col=1)
  fig.update_yaxes(tickvals=list(range(len(detectors) + 1)),
                   ticktext=[n for _, n in detectors] + ["<b>Identify-then-</b><br><b>Detect</b>"],
                   range=[5.6, -0.6], row=1, col=1)

  keys = ("Q Known e-SR", "Q Known, Top-20 e-SR", "Q Known, Top-5 e-SR",
          "Q Known, Top-1 e-SR", "Model-Free Tilt e-SR")
  lo, hi = 10, 300
  fig.add_scatter(x=[lo, hi, lo, lo], y=[lo, hi, hi, lo], fill="toself",
                  fillcolor=FAIL, mode="none", showlegend=False,
                  row=1, col=2)
  fig.add_scatter(x=[lo, hi, hi, lo], y=[lo, hi, lo, lo], fill="toself",
                  fillcolor=PASS, mode="none", showlegend=False,
                  row=1, col=2)
  fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                  line={"color": BOUND, "width": 3, "dash": "dash"},
                  showlegend=False, row=1, col=2)
  so = json.loads((RES / "second_order.json").read_text())
  for p, _, colour, symbol in LOCAL:
    for key in keys:
      s = d[p][key]
      ref = so[p][key.removesuffix(" e-SR")]
      if "second_order" not in ref or s["detected"]["p"] == 0:
        continue
      # Grey tick at the first-order value, joined to the second-order one.
      y = s["delay"]["mean"]
      fig.add_scatter(x=[ref["first_order"], ref["second_order"]],
                      y=[y, y], mode="lines+markers", showlegend=False,
                      line={"color": "#9a9a9a", "width": 1.5},
                      marker={"symbol": ["line-ns", "circle"],
                              "size": [12, 0], "color": "#9a9a9a",
                              "line": {"width": 2, "color": "#9a9a9a"}},
                      row=1, col=2)
      dot(fig, ref["second_order"], y, colour, symbol, s["delay"]["se"],
          hollow=s["censored"], col=2, horizontal=False)
  fig.add_annotation(x=np.log10(150), y=np.log10(260), text="slower",
                     showarrow=False, font={"size": 18, "color": "#C0392B"},
                     row=1, col=2)
  fig.add_annotation(x=np.log10(150), y=np.log10(16), text="faster",
                     showarrow=False, font={"size": 18, "color": "#1A7F3C"},
                     row=1, col=2)
  fig.update_xaxes(type="log", range=[1, np.log10(hi)],
                   tickvals=[10, 30, 100, 300],
                   title_text="log A/ĝ + v̂/ĝ² + 1 (Tokens)",
                   title_font={"size": 21}, row=1, col=2)
  fig.update_yaxes(type="log", range=[1, np.log10(hi)], showgrid=True,
                   tickvals=[10, 30, 100],
                   title_text="Mean Delay (Tokens)", title_standoff=2,
                   title_font={"size": 21},
                   row=1, col=2)

  rules = (("Oracle", "Oracle"), ("P Known", "P Known"),
           ("P Unknown", "<b>Identify-then-</b><br><b>Detect</b>"),
           ("Infimum", "Infimum"))
  fig.add_hrect(y0=1.5, y1=2.5, fillcolor=OURS, line_width=0,
                row=1, col=3, exclude_empty_subplots=False)
  for (p, _, colour, symbol), off in zip(LOCAL, offsets):
    for j, (key, _) in enumerate(rules):
      s = u[p][key]
      dot(fig, s["delay"]["mean"], j + off, colour, symbol,
          s["delay"]["se"], hollow=s["censored"], col=3)
      if s["censored"]:
        fig.add_annotation(x=s["delay"]["mean"] + 2 * s["delay"]["se"],
                           y=j + off,
                           text=f"{100 * s['detected']['p']:.0f}% found",
                           showarrow=False, xanchor="left", xshift=6,
                           font={"size": 18, "color": colour}, row=1, col=3)
  fig.update_xaxes(range=[0, 135], tickvals=[0, 50, 100],
                   title_text="Mean Delay (Tokens)", title_font={"size": 21},
                   row=1, col=3)
  fig.update_yaxes(tickvals=list(range(len(rules))),
                   ticktext=[n for _, n in rules], range=[3.6, -0.6],
                   row=1, col=3)
  legend(fig, LOCAL, "Bound")
  style(fig, 1150, 480)
  fig.update_layout(margin={"r": 60},
                    xaxis={"domain": [0.0, 0.29]},
                    xaxis2={"domain": [0.39, 0.62]},
                    xaxis3={"domain": [0.79, 0.97]})
  # Centre each subplot title over its moved panel.
  for ann, (a, b) in zip(fig.layout.annotations[:3],
                         ((0.0, 0.29), (0.39, 0.62), (0.79, 0.97))):
    ann.x = (a + b) / 2
  fig.write_image(FIG / "detect_summary.pdf")


def api_figure() -> None:
  """Live APIs: call noise against model gaps, false alarms and delays."""
  res = json.loads((RES / "api.json").read_text())
  # Post-change model of each scenario, coloured as in the other figures.
  scenarios = (("Version Update", "(1) Version Update", "#4D4D4D", "diamond"),
               ("Cheaper Model", "(2) Cheaper Model", "#8C6D31", "square"),
               ("Open-Weight Swap", "(3) Open-Weight Swap", "#0072B2",
                "circle"))
  # Panel order follows Figure 6: false alarms, delay against second
  # order, delays; the model gap against call noise comes last.
  fig = make_subplots(rows=1, cols=4, subplot_titles=(
      "(a) False Alarms ÷ Bound", "(b) Delay vs Second Order",
      "(c) Delay After Switch", "(d) KL Rate vs Noise"))
  # Panel (d): KL rate of each change (the Q-known growth, KL(Q || P) on the
  # top-20 buckets, averaged over canaries) against the per-call KL noise of
  # the pre-change models (90th percentile, the larger of the two).
  so = json.loads((RES / "api_second_order.json").read_text())
  noise = max(so["noise_kl"][m]["q90"]
              for m in ("gpt-4o (08-06)", "gpt-4o-mini"))
  fig.add_vrect(x0=1e-3, x1=noise, fillcolor="rgba(120,120,120,0.13)",
                line_width=0, row=1, col=4, exclude_empty_subplots=False)
  for j, (sc, _, colour, symbol) in enumerate(scenarios):
    dot(fig, so[sc]["Q Known"]["g"], j, colour, symbol, col=4)
  fig.add_vline(x=noise, line={"color": BOUND, "width": 3, "dash": "dash"},
                row=1, col=4)
  fig.add_annotation(x=np.log10(noise), y=2.55, text="Call<br>Noise",
                     showarrow=False, xanchor="right", xshift=-6,
                     font={"size": 18, "color": INK2}, row=1, col=4)
  fig.update_xaxes(type="log", range=[-3, 1.1],
                   tickvals=[1e-3, 0.1, 10],
                   ticktext=["0.001", "0.1", "10"], tickangle=0,
                   title_text="KL Rate (Nats/Call)", title_font={"size": 21},
                   row=1, col=4)
  fig.update_yaxes(tickvals=[0, 1, 2], ticktext=["(1)", "(2)", "(3)"],
                   range=[2.8, -0.6], row=1, col=4)
  # Panels 2 and 3: e-SR at A = 1000, by e-value and scenario.
  detectors = (("Q Known SR", "Q Known"), ("Surrogate SR", "Surrogate"),
               ("Model-Free SR", "Model-Free Tilt"))
  offsets = (-0.22, 0.0, 0.22)
  fig.add_vrect(x0=0, x1=1, fillcolor=PASS, line_width=0, row=1, col=1,
                exclude_empty_subplots=False)
  fig.add_vrect(x0=1, x1=1.3, fillcolor=FAIL, line_width=0, row=1, col=1,
                exclude_empty_subplots=False)
  for (sc, _, colour, symbol), off in zip(scenarios, offsets):
    for j, (key, _) in enumerate(detectors):
      s = res["detection"][sc][key]["1000"]
      dot(fig, s["false_by_nu"] / s["bound"], j + off, colour, symbol,
          s["false_se"] / s["bound"], col=1)
      censored = s["detected"] < 1
      dot(fig, s["mean_delay"], j + off, colour, symbol,
          s["se_delay"] or None, hollow=censored, col=3)
      if censored:
        fig.add_annotation(
            x=np.log10(s["mean_delay"]), y=j + off,
            text=f"{100 * s['detected']:.0f}% found", showarrow=False,
            xanchor="right", xshift=-14,
            font={"size": 17, "color": colour}, row=1, col=3)
  fig.add_vline(x=1, line={"color": BOUND, "width": 3, "dash": "dash"},
                row=1, col=1)
  fig.update_xaxes(range=[0, 1.3], tickvals=[0, 0.5, 1],
                   title_text="Rate ÷ Bound m/A", title_font={"size": 21},
                   row=1, col=1)
  fig.update_xaxes(type="log", range=[0, np.log10(400)],
                   tickvals=[1, 10, 100],
                   title_text="Mean Delay (Calls)", title_font={"size": 21},
                   row=1, col=3)
  for col in (1, 3):
    fig.update_yaxes(tickvals=[0, 1, 2],
                     ticktext=[n for _, n in detectors], range=[2.6, -0.6],
                     row=1, col=col)
  # Panel (b): as in Figure 6 (centre), mean delay against the second-order
  # value; e-values with negative growth or censored delays are omitted.
  lo, hi = 1, 150
  fig.add_scatter(x=[lo, hi, lo, lo], y=[lo, hi, hi, lo], fill="toself",
                  fillcolor=FAIL, mode="none", showlegend=False, row=1, col=2)
  fig.add_scatter(x=[lo, hi, hi, lo], y=[lo, hi, lo, lo], fill="toself",
                  fillcolor=PASS, mode="none", showlegend=False, row=1, col=2)
  fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line={
      "color": BOUND, "width": 3, "dash": "dash"}, showlegend=False,
                  row=1, col=2)
  for sc, _, colour, symbol in scenarios:
    for key, _ in detectors:
      ref = so[sc][key.removesuffix(" SR")]
      s = res["detection"][sc][key]["1000"]
      if "second_order" not in ref or s["detected"] < 1:
        continue
      y = s["mean_delay"]
      fig.add_scatter(x=[ref["first_order"], ref["second_order"]],
                      y=[y, y], mode="lines+markers", showlegend=False,
                      line={"color": "#9a9a9a", "width": 1.5},
                      marker={"symbol": ["line-ns", "circle"],
                              "size": [12, 0], "color": "#9a9a9a",
                              "line": {"width": 2, "color": "#9a9a9a"}},
                      row=1, col=2)
      dot(fig, ref["second_order"], y, colour, symbol, s["se_delay"],
          col=2, horizontal=False)
  fig.update_xaxes(type="log", range=[0, np.log10(hi)],
                   tickvals=[1, 10, 100],
                   title_text="log A/ĝ + v̂/ĝ² + 1", title_font={"size": 21},
                   row=1, col=2)
  fig.update_yaxes(type="log", range=[0, np.log10(hi)], tickvals=[1, 10],
                   showgrid=True, row=1, col=2)
  for _, name, colour, symbol in scenarios:
    fig.add_scatter(x=[None], y=[None], mode="markers", name=name,
                    marker={"symbol": symbol, "size": 14, "color": colour})
  fig.add_scatter(x=[None], y=[None], mode="lines", name="Noise or Bound",
                  line={"color": BOUND, "width": 3, "dash": "dash"})
  style(fig, 1450, 500)
  fig.update_layout(font={"size": 27},
                    legend={"font": {"size": 25}, "y": -0.34})
  fig.update_xaxes(title_font={"size": 25})
  domains = ((0.12, 0.27), (0.33, 0.47), (0.635, 0.765), (0.82, 0.99))
  fig.update_layout(margin={"r": 25},
                    **{f"xaxis{'' if i == 0 else i + 1}": {"domain": d}
                       for i, d in enumerate(domains)})
  for ann, (a, b) in zip(fig.layout.annotations[:4], domains):
    ann.x = (a + b) / 2
    ann.font = {"size": 22, "color": INK}
  fig.write_image(FIG / "api_summary.pdf")


def main() -> None:
  ident_figure()
  detect_figure()
  api_figure()


if __name__ == "__main__":
  main()
