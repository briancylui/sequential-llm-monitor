"""Plotly figures for the interim deck (nanoGPT pair). Writes results/deck/*.png and results/deck/numbers.json."""
import json
import re
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modelwatch import detectors as D
from modelwatch.engine import TILT_GRID

OUT = Path("results/deck")
OUT.mkdir(parents=True, exist_ok=True)
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", ink="#14233b", mid="#52514e", red="#c0392b", grid="#e6e4df")
FONT = dict(family="Helvetica, Arial, sans-serif", size=26, color=C["ink"])
NUM = {}


def load(run):
    z = np.load(f"data/traces/nano_{run}.npz")
    return {k: z[k].astype(np.float64) if z[k].dtype.kind == "f" else z[k] for k in z.files}


def style(fig, w=1600, h=700, legend=None, **kw):
    fig.update_layout(template="plotly_white", font=FONT, width=w, height=h, margin=dict(l=110, r=40, t=40, b=100),
                      legend=dict(bgcolor="rgba(255,255,255,0.85)", **(legend or {})), paper_bgcolor="white",
                      plot_bgcolor="white", **kw)
    fig.update_xaxes(gridcolor=C["grid"], zeroline=False, linecolor=C["mid"], ticks="outside")
    fig.update_yaxes(gridcolor=C["grid"], zeroline=False, linecolor=C["mid"], ticks="outside")
    return fig


def save(fig, name):
    print("writing", name, flush=True)
    fig.write_image(OUT / f"{name}.png", scale=1)


def paths(r):
    return {"Q known": D.sr_path(r["logq"] - r["logp"]),
            "Surrogate": D.sr_path(r["logs"] - r["logp"]),
            "Model-free": D.mixture_sr_path(np.stack([r[f"tilt{t}"] for t in TILT_GRID]))}


NAME = {"Q known": r"$\hat q=q\ (Q\text{ known})$", "Surrogate": r"$\hat q=\theta_{500}\ (\text{surrogate})$", "Model-free": r"$\text{model-free (only } p)$"}
COL = {"Q known": C["blue"], "Surrogate": C["orange"], "Model-free": C["aqua"]}

# ---- 1. training curve
log = Path("results/train_nanogpt.log").read_text()
rows = [tuple(map(float, m)) for m in re.findall(r"iter (\d+) train ([\d.]+) val ([\d.]+) \((\d+)s\)", log)]
it, tr, va, sec = map(np.array, zip(*rows))
NUM["train"] = dict(iters=it.tolist(), train=tr.tolist(), val=va.tolist(), seconds=sec.tolist())
fig = go.Figure()
fig.add_scatter(x=it, y=tr, mode="lines+markers", name=r"$\text{train}$", line=dict(color=C["mid"], width=3, dash="dot"), marker=dict(size=12))
fig.add_scatter(x=it, y=va, mode="lines+markers", name=r"$\text{validation}$", line=dict(color=C["blue"], width=4), marker=dict(size=14))
for x, lab in ((500, r"$\text{surrogate } \hat q=\theta_{500}$"), (1000, r"$\text{cheap } Q=\theta_{1000}$"),
               (2000, r"$\text{premium } P=\theta_{2000}$"), (4000, r"$\text{overfit, unused}$")):
    y = va[list(it).index(x)]
    fig.add_annotation(x=np.log10(x), y=y, text=lab, showarrow=True, arrowhead=0, ax=70 if x < 4000 else -30, ay=-70)
style(fig, h=640, xaxis_title=r"$\text{training iteration}$", yaxis_title=r"$\text{validation loss (nats / char)}$",
      legend=dict(x=.7, y=.95))
fig.update_xaxes(type="log", tickvals=it.tolist())
save(fig, "train")

# ---- 2. one stream, change at nu
r = load("chg")
nu = r["src"].argmax(1).astype(int)
N, H = r["logp"].shape
pp = paths(r)
c = 1e4
i = int(np.argsort(np.abs(nu - np.median(nu)))[1])
fig = go.Figure()
t = np.arange(1, H + 1)
for nm, p in pp.items():
    fig.add_scatter(x=t, y=p[i] / np.log(10), name=NAME[nm], line=dict(color=COL[nm], width=3.5))
fig.add_hline(y=np.log10(c), line=dict(color=C["red"], dash="dot", width=3))
fig.add_annotation(x=40, y=np.log10(c) + .5, xanchor="left", text=r"$\text{threshold } A=1/\alpha=10^{4}$", showarrow=False, font=dict(color=C["red"]))
fig.add_vline(x=nu[i], line=dict(color=C["mid"], dash="dash", width=2.5))
fig.add_annotation(x=nu[i] - 8, y=6.4, xanchor="right", text=r"$\text{change } P\to Q \text{ at } \nu=%d$" % nu[i], showarrow=False)
T = int(D.first_crossing(pp["Q known"][i:i + 1], c)[0])
fig.add_annotation(x=T, y=np.log10(c), ax=nu[i] + 170, ay=7.2 - 1.6, axref="x", ayref="y", bgcolor="white",
                   text=r"$T_A=%d,\ \ T_A-\nu=%d$" % (T, T - nu[i]), showarrow=True, arrowhead=2, arrowwidth=2)
fig.add_shape(type="line", x0=nu[i], x1=T, y0=-1.9, y1=-1.9, line=dict(color=C["ink"], width=4))
fig.add_annotation(x=(nu[i] + T) / 2, y=-1.9, yshift=22, text=r"$\text{delay}$", showarrow=False)
style(fig, xaxis_title=r"$\text{tokens sampled } t$", yaxis_title=r"$\log_{10} R_t$", legend=dict(x=.01, y=.98))
fig.update_yaxes(range=[-2.5, 7.4])
save(fig, "stream")
NUM["stream"] = dict(nu=int(nu[i]), T=T)

# ---- 3. all streams aligned at the change
lag = np.arange(-400, int((H - nu).min()))
fig = go.Figure()
for nm in ("Q known", "Surrogate", "Model-free"):
    p = pp[nm] / np.log(10)
    A = np.full((N, len(lag)), np.nan)
    for s in range(N):
        idx = nu[s] + lag - 1
        ok = (idx >= 0) & (idx < H)
        A[s, ok] = p[s, idx[ok]]
    q10, q50, q90 = np.nanpercentile(A, [10, 50, 90], axis=0)
    rgb = tuple(int(COL[nm][k:k + 2], 16) for k in (1, 3, 5))
    fig.add_scatter(x=np.r_[lag, lag[::-1]], y=np.r_[q90, q10[::-1]], fill="toself", fillcolor=f"rgba{rgb + (0.15,)}",
                    line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=lag, y=q50, name=NAME[nm], line=dict(color=COL[nm], width=3.5))
fig.add_hline(y=np.log10(c), line=dict(color=C["red"], dash="dot", width=3))
fig.add_vline(x=0, line=dict(color=C["mid"], dash="dash", width=2.5))
fig.add_annotation(x=-6, y=6.4, xanchor="right", text=r"$\text{change } P\to Q$", showarrow=False)
fig.add_annotation(x=-390, y=np.log10(c) + .45, xanchor="left", text=r"$A=10^{4}$", showarrow=False, font=dict(color=C["red"]))
style(fig, xaxis_title=r"$\text{tokens since the change } t-\nu$", yaxis_title=r"$\log_{10} R_t$", legend=dict(x=.01, y=.98))
fig.update_yaxes(range=[-2.5, 7])
save(fig, "fan")

# ---- 4. delay profile
cs = [1e4, 1e5, 1e6]
fig = go.Figure()
NUM["delay"] = {}
for nm in ("Q known", "Surrogate", "Model-free"):
    xs, ys = [], []
    NUM["delay"][nm] = {}
    for cc in cs:
        tt = D.first_crossing(pp[nm], cc)
        pre = tt <= nu
        d = (tt - nu)[~pre]
        det = np.isfinite(d)
        NUM["delay"][nm][f"{cc:.0e}"] = dict(false_alarm_pre=int(pre.sum()), detected=int(det.sum()), n=int(N),
                                             median=float(np.median(d[det])) if det.any() else None)
        xs += [f"10^{int(np.log10(cc))}"] * int(det.sum())
        ys += d[det].tolist()
    fig.add_box(x=xs, y=ys, name=NAME[nm], marker_color=COL[nm], line=dict(width=2.5), boxpoints=False)
style(fig, boxmode="group", xaxis_title=r"$\text{threshold } A$", yaxis_title=r"$\text{delay } T_A-\nu \text{ (tokens)}$",
      legend=dict(x=.01, y=.98))
fig.update_xaxes(ticktext=[r"$10^{4}$", r"$10^{5}$", r"$10^{6}$"], tickvals=["10^4", "10^5", "10^6"])
save(fig, "delay")
NUM["chg"] = dict(streams=int(N), tokens=int(H), nu_median=float(np.median(nu)), nu_min=int(nu.min()), nu_max=int(nu.max()))

# ---- 5. confidence sequence over the checkpoint family
alpha = .05
fig = go.Figure()
NUM["cs"] = {}
for run, truth, lab, col in (("alt", 1, r"\theta^\star=\theta_{1000}", C["blue"]), ("null", 0, r"\theta^\star=\theta_{2000}", C["orange"])):
    z = load(run)
    L = np.stack([np.cumsum(z[k], 1) for k in ("logp", "logq", "logs")])  # theta_2000, theta_1000, theta_500
    K, n, T_ = L.shape
    alive = np.ones((K, n, T_), bool)
    for j in range(K):
        others = [k for k in range(K) if k != j]
        logM = np.logaddexp(*[L[k] for k in others]) - np.log(2) - L[j]
        alive[j] = np.maximum.accumulate(logM, axis=1) < np.log(1 / alpha)
    single = alive[truth] & (alive.sum(0) == 1)
    cover = alive[truth].all(1).mean()
    first = np.where(single.any(1), single.argmax(1) + 1, np.inf)
    NUM["cs"][run] = dict(coverage=float(cover), median_tokens_to_singleton=float(np.median(first)),
                          share_singleton_end=float(single[:, -1].mean()), streams=int(n), tokens=int(T_))
    tt = np.arange(1, T_ + 1)
    fig.add_scatter(x=tt, y=single.mean(0), name=r"$%s:\ \bigcap_{s\le t}C_s=\{\theta^\star\}$" % lab, line=dict(color=col, width=4))
    fig.add_scatter(x=tt, y=alive[truth].mean(0), name=r"$%s:\ \theta^\star\in\bigcap_{s\le t}C_s$" % lab, line=dict(color=col, width=3, dash="dot"))
fig.add_hline(y=1 - alpha, line=dict(color=C["red"], dash="dot", width=2))
fig.add_annotation(x=T_ * .98, y=1 - alpha - .04, xanchor="right", text=r"$1-\alpha$", showarrow=False, font=dict(color=C["red"]))
style(fig, xaxis_title=r"$\text{tokens sampled } t$", yaxis_title=r"$\text{share of streams}$", legend=dict(x=.45, y=.45))
fig.update_xaxes(type="log")
fig.update_yaxes(range=[0, 1.04])
save(fig, "cs")

# ---- text samples
chars = __import__("torch").load("data/ckpt/vocab.pt")["chars"]
for run in ("null", "alt"):
    z = np.load(f"data/traces/nano_{run}.npz")
    NUM[f"sample_{run}"] = "".join(chars[int(k)] for k in z["token"][3, :260])
Path(OUT / "numbers.json").write_text(json.dumps(NUM, indent=1))
print(json.dumps({k: v for k, v in NUM.items() if k != "train"}, indent=1)[:3000])
