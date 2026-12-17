"""Render the deck's equations with LaTeX to path-only SVGs (results/deck/math/*.svg) plus a size manifest."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

OUT = Path("results/deck/math")
OUT.mkdir(parents=True, exist_ok=True)
PX_PER_PT = 3.0  # 10pt LaTeX -> about 30px on a 1920x1080 slide
INK, LIGHT, ACCENT = "14233B", "F6F3EC", "B8460F"

EQ = {
    # setup
    "token_law": (r"X_n \mid X_{\max(1,\,n-W)}, \dots, X_{n-1} \;\sim\; \mathrm{Categorical}\big(p_{\theta}(\,\cdot \mid X_{\max(1,n-W)}^{\,n-1})\big)", INK),
    "vocab": (r"\text{vocabulary } [V]=\{1,\dots,V\},\quad \theta\in\mathbb{R}^{k},\quad W=\text{context window}", INK),
    "change": (r"X_n \sim \begin{cases} P_{\theta_0} & n<\nu \\ P_{\theta}\ \text{ or }\ Q_{\phi} & n\ge \nu\end{cases}", INK),
    "lr": (r"E_t=\prod_{i=1}^{t}\frac{q(X_i\mid X_1,\dots,X_{i-1})}{p(X_i\mid X_1,\dots,X_{i-1})}", INK),
    "mart": (r"\mathbb{E}_P\!\left[\tfrac{q(X_i\mid X_{<i})}{p(X_i\mid X_{<i})}\,\middle|\,X_{<i}\right]=1", INK),
    "sr": (r"R_t=\sum_{j=1}^{t}\prod_{i=j}^{t}L_i = L_t\,(R_{t-1}+1),\qquad T_A=\inf\{t: R_t\ge A\}", INK),
    "arl": (r"\mathbb{E}_P[T_A]\ \ge\ A,\qquad \mathbb{P}_P(T_A\le m)\ \le\ \frac{m}{A}", INK),
    "delay": (r"\mathbb{E}_\nu\!\left[T_A-\nu \mid T_A>\nu\right]\ \lesssim\ \frac{\log A}{\rho},\qquad \rho\approx \mathrm{KL}\big(q_t\,\|\,p_t\big)\ \text{per token}", INK),
    "goal": (r"\max\ \mathbb{E}_P[T]\qquad \text{and}\qquad \min\ \mathbb{E}_\nu\!\left[(T-\nu)^+\right]", INK),
    "Lt": (r"L_t=\frac{\hat q_t(X_t)}{p_t(X_t)}", INK),
    # confidence sequence
    "cs_mart": (r"M_t(\theta)=\prod_{i=1}^{t}\frac{\hat q_{i}(X_i\mid X_{<i})}{p_{\theta}(X_i\mid X_{<i})},\qquad \hat q_i\ \text{predictable (mixture or plug-in } \hat\theta_{i-1})", INK),
    "cs_set": (r"C_t=\Big\{\theta:\ M_t(\theta)<\tfrac{1}{\alpha}\Big\},\qquad \textstyle\bigcap_{s\le t}C_s\ \downarrow", INK),
    "cs_cov": (r"\mathbb{P}_{\theta^\star}\!\Big(\theta^\star\in \textstyle\bigcap_{s\le t}C_s\ \ \forall t\ge1\Big)\ \ge\ 1-\alpha", INK),
    "cs_fin": (r"\theta\in\{\theta_{500},\,\theta_{1000},\,\theta_{2000}\}", INK),
    # inline symbols
    "P": (r"P", INK), "Q": (r"Q", INK), "PtoQ": (r"P_{\theta_0}\ \to\ P_{\theta}\ \text{ or }\ Q_{\phi}", INK),
    "PtoQ_light": (r"P_{\theta_0}\ \to\ Q_{\phi}", LIGHT),
    "PtoQ_nu_light": (r"P_{\theta_0}\ \to\ Q_{\phi}\quad\text{at time } t=\nu", LIGHT),
    "pt": (r"p_t(\cdot\mid X_{<t})", INK),
    "full": (r"p_t(x),\ \forall x\in[V]", INK),
    "top20": (r"p_t(x),\ x\in\mathrm{top}\text{-}20", INK),
    "none": (r"\text{text } X_t \text{ only}", INK),
    "c4": (r"A=10^{4}", "4D5868"),
    "alpha05": (r"\alpha=0.05", INK),
    "c4_ink": (r"A=10^{4}", INK),
}

TEX = r"""\documentclass[10pt,border=1pt]{standalone}
\usepackage{amsmath,amssymb,xcolor}
\begin{document}\color[HTML]{%s}$\displaystyle %s$\end{document}"""

manifest = {}
with tempfile.TemporaryDirectory() as d:
    for name, (src, col) in EQ.items():
        (Path(d) / "e.tex").write_text(TEX % (col, src))
        subprocess.run(["latex", "-interaction=nonstopmode", "-halt-on-error", "e.tex"], cwd=d, check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run(["dvisvgm", "--no-fonts", "--exact-bbox", "-o", str(Path.cwd() / OUT / f"{name}.svg"), "e.dvi"],
                       cwd=d, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        svg = (OUT / f"{name}.svg").read_text()
        w, h = (float(re.search(fr"{k}='([\d.]+)pt'", svg).group(1)) for k in ("width", "height"))
        manifest[name] = dict(w=round(w * PX_PER_PT), h=round(h * PX_PER_PT))
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps(manifest))
