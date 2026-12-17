"""Replay all detectors on saved traces. Writes results/summary.json and results/figures/*."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from modelwatch import detectors as D
from modelwatch.engine import TILT_GRID

TR, FIG = Path("data/traces"), Path("results/figures")
FIG.mkdir(parents=True, exist_ok=True)
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", magenta="#e87ba4",
         green="#008300", violet="#6250d6", red="#e34948", ink="#0b0b0b", mid="#52514e", grid="#e6e4df")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": C["mid"], "axes.labelcolor": C["ink"], "xtick.color": C["mid"],
                     "ytick.color": C["mid"], "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": .7,
                     "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 100, "savefig.dpi": 220,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
PAIRS = {"nano": "nanoGPT char (2000 vs 1000 iters)", "smol": "SmolLM2 360M vs 135M", "gpt2": "GPT-2 medium vs small"}
CS = [20, 100, 1000, 10000, 100000]
S = {}


def load(pair, run):
    f = TR / f"{pair}_{run}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k].astype(np.float64) if z[k].dtype.kind == "f" else z[k] for k in z.files}


def save(name):
    plt.savefig(FIG / f"{name}.pdf")
    plt.savefig(FIG / f"{name}.png")
    plt.close()


def factors(r):
    """Log e-factor arrays. tilt is a grid (n_grid, n, T)."""
    f = {"oracle": r["logq"] - r["logp"], "surrogate": r["logs"] - r["logp"],
         "tilt": np.stack([r[f"tilt{t}"] for t in TILT_GRID])}
    for k in (1, 5, 20):
        f[f"oracle_k{k}"], f[f"surrogate_k{k}"] = r[f"q_k{k}"], r[f"s_k{k}"]
    f["tilt_k20"] = np.stack([r[f"tilt{t}_k20"] for t in TILT_GRID])
    return f


def path(lf):
    return D.mixture_sr_path(lf) if lf.ndim == 3 else D.sr_path(lf)


def z_resid(r):
    y = -r["logp"] - r["H"]
    return y, r["V"], y / np.sqrt(np.maximum(r["V"], 1e-3))


def summarize_delay(t, horizon):
    det = np.isfinite(t)
    tt = np.where(det, t, horizon)
    return dict(n=int(len(t)), detected=float(det.mean()), median=float(np.median(tt)), mean_restricted=float(tt.mean()),
                se=float(tt.std() / np.sqrt(len(t))))


def unigram_llr(train_p, train_q, x):
    """Naive i.i.d. factor: marginal token frequencies, ignoring history."""
    v = int(max(train_p.max(), train_q.max(), x.max())) + 1
    a = 0.5
    cp = np.bincount(train_p.astype(int).ravel(), minlength=v) + a
    cq = np.bincount(train_q.astype(int).ravel(), minlength=v) + a
    lp, lq = np.log(cp / cp.sum()), np.log(cq / cq.sum())
    return (lq - lp)[x.astype(int)]


def validity(pair):
    n, a = load(pair, "null"), load(pair, "alt")
    if n is None or a is None:
        return
    out = {}
    f = factors(n)
    N, T = n["logp"].shape
    half = N // 2
    naive = unigram_llr(n["token"][:half], a["token"], n["token"][half:])
    f_all = {"oracle": f["oracle"], "surrogate": f["surrogate"], "tilt": f["tilt"], "naive_iid_unigram": naive}
    for name, lf in f_all.items():
        p = path(lf)
        out[name] = {}
        for c in CS[:4]:
            t = D.first_crossing(p, c)
            ms = [m for m in (T // 10, T // 3, T) if m > 0]
            out[name][str(c)] = dict(restricted_mean=D.censored_mean(t, T), exposure_arl=D.kaplan_meier_rate(t, T),
                                     p_alarm={str(m): float((t <= m).mean()) for m in ms},
                                     bound={str(m): min(1.0, m / c) for m in ms})
    out["mean_factor"] = {k: float(np.exp(np.clip(v, -50, 50)).mean()) for k, v in f_all.items() if v.ndim == 2}
    out["streams"], out["tokens"] = N, T
    return out


def fa_threshold_baselines(pair, m, alpha=.05):
    """Empirically calibrate classical baselines to P(T<=m) <= alpha on null traces."""
    n = load(pair, "null")
    y, v, z = z_resid(n)
    y, v, z = y[:, :m], v[:, :m], z[:, :m]
    h = np.quantile(D.gaussian_cusum_path(z).max(axis=1), 1 - alpha)
    block = 64 if pair != "nano" else 128
    mb = max(m // block, 1)
    from scipy.stats import norm
    zc = norm.ppf(1 - alpha / (2 * mb))  # Bonferroni across blocks
    return dict(h=float(h), block=block, zc=float(zc))


def delay_table(pair):
    a = load(pair, "alt")
    n = load(pair, "null")
    if a is None or n is None:
        return
    f = factors(a)
    Tn = n["logp"].shape[1]
    H = a["logp"].shape[1]
    res = {}
    for name in ["oracle", "surrogate", "tilt", "oracle_k20", "oracle_k5", "oracle_k1", "surrogate_k20", "surrogate_k5",
                 "surrogate_k1", "tilt_k20"]:
        p = path(f[name])
        res[name] = {str(c): summarize_delay(D.first_crossing(p, c), H) for c in CS}
        res[name + "_cusum"] = {} if "_k" in name or name == "tilt" else {
            str(c): summarize_delay(D.first_crossing(D.cusum_path(f[name]), c), H) for c in CS}
    b = fa_threshold_baselines(pair, Tn)
    y, v, z = z_resid(a)
    res["gauss_cusum_calibrated"] = summarize_delay(D.first_crossing(np.log(np.maximum(D.gaussian_cusum_path(z), 1e-300)), b["h"]), H)
    res["block_z"] = summarize_delay(D.block_z_alarm(y, v, b["block"], b["zc"]), H)
    # the same false-alarm target for e-detectors, from P(T<=m) <= m/c, without any calibration data
    c = Tn / .05
    res["edetector_at_same_target"] = dict(c=c, oracle=summarize_delay(D.first_crossing(path(f["oracle"]), c), H),
                                           surrogate=summarize_delay(D.first_crossing(path(f["surrogate"]), c), H),
                                           tilt=summarize_delay(D.first_crossing(path(f["tilt"]), c), H))
    res["baseline_cal"] = b
    res["rates"] = dict(kl_qp=float(a["kl_qp"].mean()), d_half=float(a["d_half"].mean()), kl_qs=float(a["kl_qs"].mean()),
                        growth_surrogate=float((a["kl_qp"] - a["kl_qs"]).mean()), tv=float(a["tv"].mean()),
                        empirical_oracle=float(f["oracle"].mean()), empirical_surrogate=float(f["surrogate"].mean()),
                        kl_qp_p10=float(np.quantile(a["kl_qp"], .1)), kl_qp_p90=float(np.quantile(a["kl_qp"], .9)),
                        excess_surprisal_under_q=float((-a["logp"] - a["H"]).mean()))
    dom = a["domains"]
    res["domain_kl"] = {str(dom[i]): float(a["kl_qp"][a["domain"] == i].mean()) for i in range(len(dom))}
    return res


def info_clock(pair):
    a = load(pair, "alt")
    if a is None:
        return
    lf = a["logq"] - a["logp"]
    p = D.sr_path(lf)
    N, T = lf.shape
    cumkl, cumd = np.cumsum(a["kl_qp"], 1), np.cumsum(a["d_half"], 1)
    cumsg, cumrs = np.cumsum(a["kl_qp"] - a["kl_qs"], 1), np.cumsum(a["r_half_s"], 1)
    ps = D.sr_path(a["logs"] - a["logp"])
    rows, cov = [], {}
    for c in CS:
        t = D.first_crossing(p, c)
        ok = np.isfinite(t)
        idx = (t[ok] - 1).astype(int)
        rows.append(dict(log_c=float(np.log(c)), mean_info=float(cumkl[np.where(ok)[0], idx].mean()) if ok.any() else None,
                         sd_info=float(cumkl[np.where(ok)[0], idx].std()) if ok.any() else None,
                         mean_tokens=float(t[ok].mean()) if ok.any() else None, sd_tokens=float(t[ok].std()) if ok.any() else None))
        for eps in (.01, .05, .2):
            bar = np.log(c) + 2 * np.log(1 / eps)
            nb = D.first_crossing(cumd, np.exp(bar))
            ch = np.isfinite(nb)
            cov[f"oracle|c={c}|eps={eps}"] = dict(streams=int(ch.sum()), violation=float((t[ch] > nb[ch]).mean()) if ch.any() else None)
            ts = D.first_crossing(ps, c)
            ns = D.first_crossing(cumrs, np.exp(bar)) if (cumrs > bar).any() else np.full(N, np.inf)
            ch2 = np.isfinite(ns)
            cov[f"surrogate|c={c}|eps={eps}"] = dict(streams=int(ch2.sum()), violation=float((ts[ch2] > ns[ch2]).mean()) if ch2.any() else None)
    return dict(rows=rows, certificate=cov)


def tolerance(pair):
    out = {}
    for run in ("b8", "b4"):
        r = load(pair, run)
        if r is None:
            continue
        lf = r["logs"] - r["logp"]
        lq = r["logq"] - r["logp"]
        H = lf.shape[1]
        tv = r["tv"]
        e = dict(tv_median=float(np.median(tv)), tv_p90=float(np.quantile(tv, .9)), tv_p99=float(np.quantile(tv, .99)),
                 tv_max=float(tv.max()), kl_qp=float(r["kl_qp"].mean()), horizon=H, streams=lf.shape[0])
        e["alarm_rate"] = {}
        for delta in (0.0, .01, .02, .05, .1):
            lam, b = .5, 4.0
            for nm, g in (("plain", lf), ("bounded", D.bounded_mix(lf, lam, b, delta))):
                if nm == "plain" and delta > 0:
                    continue
                t = D.first_crossing(D.sr_path(g), H / .05)
                e["alarm_rate"][f"{nm}|delta={delta}"] = float(np.isfinite(t).mean())
            e[f"share_tokens_tv_gt_{delta}"] = float((tv > delta).mean())
        t = D.first_crossing(path(np.stack([r[f"tilt{x}"] for x in TILT_GRID])), H / .05)
        e["alarm_rate"]["tilt"] = float(np.isfinite(t).mean())
        t = D.first_crossing(D.sr_path(lq), H / .05)
        e["alarm_rate"]["oracle_for_quantized_alt"] = float(np.isfinite(t).mean())
        out[run] = e
    a = load(pair, "alt")
    if a is not None:
        H = a["logp"].shape[1]
        lf = a["logs"] - a["logp"]
        out["power_vs_delta"] = {}
        for delta in (0.0, .01, .02, .05, .1):
            t = D.first_crossing(D.sr_path(D.bounded_mix(lf, .5, 4.0, delta)), 1e4)
            out["power_vs_delta"][str(delta)] = summarize_delay(t, H)
    return out


def stealth(pair):
    out = {}
    for run in ["alt", "mix0.3", "mix0.1", "mix0.05"]:
        r = load(pair, run)
        if r is None:
            continue
        H = r["logp"].shape[1]
        fs = factors(r)
        e = dict(share_q=float(r["src"].mean()), horizon=H)
        for nm in ("oracle", "surrogate", "tilt"):
            e[nm] = summarize_delay(D.first_crossing(path(fs[nm]), 1e4), H)
        # bets on a fractional mix: this is what a stealth-aware auditor would run
        lam_grid = (.1, .3, 1.0)
        g = np.stack([D.bounded_mix(fs["oracle"], lam=l) for l in lam_grid])
        e["oracle_lambda_grid"] = summarize_delay(D.first_crossing(path(g), 1e4), H)
        g = np.stack([D.bounded_mix(fs["surrogate"], lam=l) for l in lam_grid])
        e["surrogate_lambda_grid"] = summarize_delay(D.first_crossing(path(g), 1e4), H)
        out[run] = e
    return out


def temperature_attack(pair):
    out = {}
    runs = sorted(p.stem.split("_", 1)[1] for p in TR.glob(f"{pair}_tau*.npz")) + ["alt"]
    for run in runs:
        r = load(pair, run)
        if r is None:
            continue
        H = r["logp"].shape[1]
        fs = factors(r)
        e = dict(excess_surprisal=float((-r["logp"] - r["H"]).mean()), kl_qp=float(r["kl_qp"].mean()), horizon=H)
        y, v, _ = z_resid(r)
        e["z_mean"] = float(y.sum(1).mean() / np.sqrt(v.sum(1).mean()))
        for nm in ("oracle", "surrogate", "tilt"):
            e[nm] = summarize_delay(D.first_crossing(path(fs[nm]), 1e4), H)
        out[run] = e
    return out


def change(pair):
    r = load(pair, "chg")
    if r is None:
        return
    N, H = r["logp"].shape
    nu = r["src"].argmax(1).astype(int)
    f = factors(r)
    out = dict(nu_mean=float(nu.mean()))
    for nm in ("oracle", "surrogate", "tilt"):
        p = path(f[nm])
        for c in (1000.0, 1e4):
            t = D.first_crossing(p, c)
            pre = t <= nu
            d = (t - nu)[~pre]
            out[f"{nm}|c={int(c)}"] = dict(false_alarm_pre=float(pre.mean()), **summarize_delay(d, H - nu.mean()))
    return out


def audit_rate(pair):
    a = load(pair, "alt")
    if a is None:
        return
    rng = np.random.default_rng(0)
    H = a["logp"].shape[1]
    out = {}
    for k in (1.0, .5, .25, .1):
        lf = a["logs"] - a["logp"]
        t = np.concatenate([D.first_crossing(D.sr_path(D.thin(lf, k, rng)), 1e4) for _ in range(8)])
        out[str(k)] = summarize_delay(t, H)
    return out


def regime(pair):
    """Surrogate drift under Q and P, and the quadratic prediction for its CUSUM delay."""
    a, n = load(pair, "alt"), load(pair, "null")
    if a is None or n is None:
        return
    lf, ln = a["logs"] - a["logp"], n["logs"] - n["logp"]
    s2, mu = float(lf.var()), max(float(-lf.mean()), 1e-9)
    th = 2 * mu / s2

    def walk(b):  # expected hitting time of b by Brownian motion with drift -mu, reflected at 0
        return (np.expm1(th * b) - th * b) * s2 / (2 * mu ** 2)

    rows = {str(c): dict(pred=float(np.log(c) ** 2 / s2), pred_walk=float(walk(np.log(c))),
                         **summarize_delay(D.first_crossing(D.cusum_path(lf), c), lf.shape[1])) for c in CS[1:]}
    return dict(drift_q=float(lf.mean()), drift_q_se=float(lf.mean(1).std() / np.sqrt(len(lf))), sd_q=float(np.sqrt(s2)),
                drift_p=float(ln.mean()), sd_p=float(ln.std()), rows=rows)


# ---------- figures ----------

def fig_hero(pair="smol"):
    r = load(pair, "chg")
    if r is None:
        return
    nu = r["src"].argmax(1).astype(int)
    i = int(np.argmin(np.abs(nu - np.median(nu))))
    t0, t1 = max(0, nu[i] - 250), min(r["logp"].shape[1], nu[i] + 120)
    f = factors(r)
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    x = np.arange(r["logp"].shape[1]) + 1
    for nm, col, lab in (("oracle", C["blue"], "Likelihood ratio, Q known"), ("surrogate", C["orange"], "Surrogate Q̂ ≠ Q"),
                         ("tilt", C["aqua"], "Model-free (reference only)")):
        ax.plot(x[t0:t1], path(f[nm])[i, t0:t1] / np.log(10), color=col, label=lab)
    ax.axvline(nu[i], color=C["mid"], ls="--", lw=1.2)
    ax.axhline(4, color=C["red"], lw=1.2)
    ax.text(t0 + 4, 4.15, "alarm threshold c = 10⁴", color=C["mid"], fontsize=9)
    ax.set(xlabel="served token", ylabel="log₁₀ Mₜ", ylim=(-3, 12))
    ax.text(nu[i] - 4, 11, "switch P→Q", ha="right", color=C["mid"], fontsize=9)
    ax.legend(loc="upper left", bbox_to_anchor=(0, .86))
    save("hero")


def fig_validity():
    ps = [p for p in PAIRS if load(p, "null") is not None and load(p, "alt") is not None]
    fig, axs = plt.subplots(1, len(ps), figsize=(3.2 * len(ps) + .4, 2.9), squeeze=False)
    for ax, pair in zip(axs[0], ps):
        n, a = load(pair, "null"), load(pair, "alt")
        N, T = n["logp"].shape
        half = N // 2
        c = 100
        ms = np.unique(np.geomspace(1, T, 40).astype(int))
        ax.plot(ms, np.minimum(1, ms / c), color=C["mid"], ls="--", lw=1.4, label="Bound m/c")
        for nm, lf, col in (("Conditional LR, Q known", n["logq"] - n["logp"], C["blue"]),
                            ("Conditional surrogate", n["logs"] - n["logp"], C["orange"]),
                            ("i.i.d. unigram LR (naive)", unigram_llr(n["token"][:half], a["token"], n["token"][half:]), C["red"])):
            t = D.first_crossing(D.sr_path(lf), c)
            ax.plot(ms, [(t <= m).mean() for m in ms], color=col, label=nm)
        ax.set(xscale="log", title=PAIRS[pair], xlabel="tokens m", ylim=(-.02, 1.02))
        ax.title.set_fontsize(9.5)
    axs[0][0].set_ylabel("P(alarm by m), no change")
    fig.legend(*axs[0][0].get_legend_handles_labels(), fontsize=8.5, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.09))
    save("validity")


def fig_delay(tab):
    ps = [p for p in PAIRS if p in tab]
    fig, axs = plt.subplots(1, len(ps), figsize=(3.2 * len(ps) + .4, 2.9), squeeze=False)
    for ax, pair in zip(axs[0], ps):
        lc = np.log10(CS)
        for nm, col, lab in (("oracle", C["blue"], "Q known"), ("oracle_k20", C["violet"], "Q known, top-20"),
                             ("surrogate", C["orange"], "Surrogate"), ("surrogate_k20", C["yellow"], "Surrogate, top-20"),
                             ("tilt", C["aqua"], "Model-free")):
            y = [tab[pair][nm][str(c)]["median"] for c in CS]
            d = [tab[pair][nm][str(c)]["detected"] for c in CS]
            y = [v if q == 1 else np.nan for v, q in zip(y, d)]
            ax.plot(lc, y, "o-", color=col, label=lab, ms=4)
        ax.set(title=PAIRS[pair], xlabel="log₁₀ threshold c")
        ax.title.set_fontsize(9.5)
    axs[0][0].set_ylabel("median delay (tokens)")
    axs[0][0].legend(fontsize=8)
    save("delay")


def fig_clock():
    ps = [p for p in PAIRS if load(p, "alt") is not None]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    mk = dict(nano="o", smol="s", gpt2="^")
    cols = dict(nano=C["blue"], smol=C["orange"], gpt2=C["aqua"])
    for pair in ps:
        a = load(pair, "alt")
        lf = a["logq"] - a["logp"]
        p = D.sr_path(lf)
        cumkl = np.cumsum(a["kl_qp"], 1)
        xs, ys, yt, st, si = [], [], [], [], []
        for c in CS:
            t = D.first_crossing(p, c)
            ok = np.isfinite(t)
            if ok.mean() < 1:
                continue
            xs.append(np.log(c)); yt.append(t.mean()); st.append(t.std())
            v = cumkl[np.arange(len(t)), (t - 1).astype(int)]
            ys.append(v.mean()); si.append(v.std())
        axs[0].errorbar(xs, yt, yerr=st, marker=mk[pair], color=cols[pair], ms=4, lw=1.6, capsize=2, label=PAIRS[pair])
        axs[1].errorbar(xs, ys, yerr=si, marker=mk[pair], color=cols[pair], ms=4, lw=1.6, capsize=2)
    lim = np.array([2.5, 12])
    axs[1].plot(lim, lim, color=C["mid"], ls="--", lw=1.3, label="y = log c")
    axs[0].set(xlabel="log c", ylabel="delay in tokens")
    axs[1].set(xlabel="log c", ylabel="Σ KL(qₜ‖pₜ) at alarm (nats)")
    axs[0].legend(fontsize=8)
    axs[1].legend(fontsize=8)
    save("clock")


def fig_topk(tab):
    ps = [p for p in PAIRS if p in tab]
    fig, ax = plt.subplots(figsize=(5, 2.9))
    cols = dict(nano=C["blue"], smol=C["orange"], gpt2=C["aqua"])
    x = ["1", "5", "20", "full"]
    for pair in ps:
        y = [tab[pair][f"oracle_k{k}"]["10000"]["median"] for k in (1, 5, 20)] + [tab[pair]["oracle"]["10000"]["median"]]
        ax.plot(x, y, "o-", color=cols[pair], label=PAIRS[pair], ms=4)
    ax.set(xlabel="probabilities visible per token (top-k)", ylabel="median delay at c = 10⁴", yscale="log")
    ax.legend(fontsize=8)
    save("topk")


def fig_regime(reg, tab):
    ps = [p for p in PAIRS if reg.get(p)]
    fig, axs = plt.subplots(1, len(ps), figsize=(3.2 * len(ps) + .4, 2.9), squeeze=False, sharey=True)
    cs = CS[1:]
    x = np.log10(cs)
    for ax, pair in zip(axs[0], ps):
        def line(key, **kw):
            y = [tab[pair][key][str(c)]["median"] if tab[pair][key][str(c)]["detected"] >= .5 else np.nan for c in cs]
            ax.plot(x, y, "o-", ms=4, **kw)
        line("oracle_cusum", color=C["blue"], label="Q known, CUSUM")
        line("surrogate_cusum", color=C["orange"], label="Surrogate, CUSUM")
        ax.plot(x, [reg[pair]["rows"][str(c)]["pred_walk"] for c in cs], color=C["mid"], ls="--", lw=1.4, label="Reflected walk, no fitting")
        ax.set(title=f"{PAIRS[pair]}\nsurrogate drift {reg[pair]['drift_q']:+.3f}, σ {reg[pair]['sd_q']:.2f}", xlabel="log₁₀ threshold c")
        ax.title.set_fontsize(9)
    axs[0][0].set_ylabel("median delay (tokens)")
    axs[0][0].legend(fontsize=8)
    save("regime")


def fig_stealth(st):
    pair = "smol"
    pts = sorted(st[pair].items(), key=lambda kv: kv[1]["share_q"])
    fig, ax = plt.subplots(figsize=(5, 2.9))
    x = [f"{v['share_q']:.0%}" for _, v in pts]
    for nm, col, lab in (("oracle", C["blue"], "Q known"), ("surrogate", C["orange"], "Surrogate"), ("tilt", C["aqua"], "Model-free")):
        ax.plot(x, [v[nm]["detected"] for _, v in pts], "o-", color=col, label=lab, ms=4)
    ax.set(xlabel="share of turns served by Q", ylabel="streams detected within horizon", ylim=(0, 1.05))
    ax.legend(fontsize=8)
    save("stealth")


def deck_figures(tab, reg):
    """Larger type for 1920×1080 slides."""
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "legend.fontsize": 14, "lines.linewidth": 2.6})
    r = load("smol", "chg")
    nu = r["src"].argmax(1).astype(int)
    i = int(np.argmin(np.abs(nu - np.median(nu))))
    f = factors(r)
    x = np.arange(r["logp"].shape[1]) + 1
    fig, ax = plt.subplots(figsize=(12, 5.3))
    for nm, col, lab in (("oracle", C["blue"], "Q known"), ("surrogate", C["orange"], "Surrogate, a different small model"),
                         ("tilt", C["aqua"], "Model-free, reference only")):
        ax.plot(x, path(f[nm])[i] / np.log(10), color=col, label=lab)
    ax.axvline(nu[i], color=C["mid"], ls="--", lw=1.6)
    ax.axhline(4, color=C["red"], lw=1.6)
    ax.set(xlabel="served token", ylabel="log₁₀ detector", ylim=(-3, 12), xlim=(0, 250))
    ax.text(3, 4.25, "alarm at c = 10⁴", color=C["mid"])
    ax.text(nu[i] - 3, 11, "switch P→Q", ha="right", color=C["mid"])
    ax.legend(loc="upper left", bbox_to_anchor=(0, .86))
    save("deck_hero")
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.9), sharey=True)
    cs = CS[1:]
    lc = np.log10(cs)
    for ax, pair in zip(axs, PAIRS):
        for key, col, lab in (("oracle_cusum", C["blue"], "Q known"), ("surrogate_cusum", C["orange"], "Surrogate")):
            ax.plot(lc, [tab[pair][key][str(c)]["median"] for c in cs], "o-", ms=6, color=col, label=lab)
        ax.plot(lc, [reg[pair]["rows"][str(c)]["pred_walk"] for c in cs], color=C["mid"], ls="--", lw=2, label="Reflected walk")
        ax.set(title=f"{ {'nano': 'nanoGPT', 'smol': 'SmolLM2', 'gpt2': 'GPT-2'}[pair]}  (drift {reg[pair]['drift_q']:+.2f})", xlabel="log₁₀ c")
    axs[0].set_ylabel("median delay (tokens)")
    axs[0].legend(loc="upper left")
    save("deck_regime")


if __name__ == "__main__":
    for pair in PAIRS:
        print("==", pair, flush=True)
        S[pair] = dict(validity=validity(pair), delay=delay_table(pair), clock=info_clock(pair), tolerance=tolerance(pair),
                       stealth=stealth(pair), temperature=temperature_attack(pair), change=change(pair), audit=audit_rate(pair), regime=regime(pair))
    S = {k: v for k, v in S.items() if v["validity"] or v["delay"]}
    Path("results/summary.json").write_text(json.dumps(S, indent=1))
    tab = {p: v["delay"] for p, v in S.items() if v["delay"]}
    if tab:
        fig_hero(); fig_validity(); fig_delay(tab); fig_clock(); fig_topk(tab)
        fig_stealth({p: v["stealth"] for p, v in S.items()})
        reg = {p: v["regime"] for p, v in S.items()}
        fig_regime(reg, tab)
        deck_figures(tab, reg)
    print("done")
