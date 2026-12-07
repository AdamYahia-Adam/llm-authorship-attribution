"""Draw the paper's three figures as PNG and PDF into figures/.

Numbers are the final results reported in the paper and README (3-seed means for
full-data models, seed 13 for Mistral-7B and the 6,000-text encoders).

    python scripts/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# --paper: no in-image titles (the LaTeX caption carries them), written to figures/paper/
PAPER = "--paper" in sys.argv
OUT = Path(__file__).resolve().parents[1] / "figures" / ("paper" if PAPER else "")
OUT.mkdir(parents=True, exist_ok=True)

# Validated categorical palette (fixed order), text inks and surface.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    if PAPER:
        for ax in fig.axes:
            ax.set_title("", loc="left")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", facecolor="white")
    plt.close(fig)


# Figure 1: seen vs unseen domains (macro-F1)
models = ["Surface\nfeatures", "TF-IDF", "RoBERTa", "DeBERTa-v3", "Mistral-7B\n(6k texts)"]
seen = [0.754, 0.880, 0.935, 0.945, 0.970]
seen_sd = [0.002, 0.003, 0.008, 0.007, 0]
unseen = [0.519, 0.495, 0.633, 0.581, 0.630]
unseen_sd = [0.001, 0.005, 0.017, 0.031, 0]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = range(len(models))
w = 0.36
for off, vals, sd, col, lab in ((-w / 2 - 0.01, seen, seen_sd, C[0], "Seen domains"),
                                (w / 2 + 0.01, unseen, unseen_sd, C[1], "Unseen domains")):
    xs = [i + off for i in x]
    ax.bar(xs, vals, w, color=col, label=lab, edgecolor="white", linewidth=1)
    ax.errorbar(xs, vals, yerr=sd, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
    for xi, v, e in zip(xs, vals, sd):
        ax.text(xi, v + e + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
ax.set_xticks(list(x), models)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Macro-F1")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.12))
ax.set_title("Figure 1. Every model loses 24–39 points on unseen domains", loc="left",
             fontsize=11, color=TEXT, pad=26)
save(fig, "fig1_domain_shift")

# Figure 2: paraphrase convergence (accuracy, 954 paired texts)
para = [("TF-IDF", 0.845, 0.528), ("RoBERTa", 0.925, 0.569), ("DeBERTa-v3", 0.951, 0.563),
        ("RoBERTa (6k)", 0.849, 0.519), ("DeBERTa-v3 (6k)", 0.829, 0.479),
        ("Mistral-7B (6k)", 0.961, 0.513)]
fig, ax = plt.subplots(figsize=(6.2, 4.4))
for (name, o, p), col in zip(para, C):
    ax.plot([0, 1], [o, p], color=col, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5)
# direct labels, nudged apart to avoid collisions
left = sorted(((o, n) for n, o, _ in para), reverse=True)
right = sorted(((p, n) for n, _, p in para), reverse=True)


def spread(items, gap=0.022):
    pos, last = {}, None
    for v, n in items:
        y = v if last is None else min(v, last - gap)
        pos[n], last = y, y
    return pos


lp, rp = spread(left), spread(right)
for (n, o, p), col in zip(para, C):
    ax.text(-0.10, lp[n], f"{n}  {o:.3f}", ha="right", va="center", fontsize=8, color=TEXT)
    ax.text(1.10, rp[n], f"{p:.3f}  {n}", ha="left", va="center", fontsize=8, color=TEXT)
    ax.plot([-0.08, -0.04], [lp[n]] * 2, color=col, linewidth=3, solid_capstyle="round", clip_on=False)
    ax.plot([1.04, 1.08], [rp[n]] * 2, color=col, linewidth=3, solid_capstyle="round", clip_on=False)
ax.set_xlim(-0.75, 1.75)
ax.set_xticks([0, 1], ["Original text", "Paraphrased"])
ax.set_ylim(0.4, 1.0)
ax.set_ylabel("Accuracy")
ax.grid(axis="x", visible=False)
ax.set_title("Figure 2. Paraphrasing pulls every model to 0.48–0.57;\nthe strongest lose the most",
             loc="left", fontsize=11, color=TEXT)
save(fig, "fig2_paraphrase_convergence")

# Figure 3: cost vs accuracy (6,000 training texts, one T4)
cost = [("RoBERTa", 8, 0.860, 0.584), ("DeBERTa-v3", 21, 0.860, 0.501),
        ("Mistral-7B", 272, 0.970, 0.630)]
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.set_xscale("log")
for t, s, u, in [(c[1], c[2], c[3]) for c in cost]:
    ax.plot([t, t], [u, s], color=GRID, linewidth=2, zorder=1)
ax.scatter([c[1] for c in cost], [c[2] for c in cost], s=60, color=C[0], label="Seen domains",
           edgecolor="white", linewidth=1.5, zorder=3)
ax.scatter([c[1] for c in cost], [c[3] for c in cost], s=60, color=C[1], label="Unseen domains",
           edgecolor="white", linewidth=1.5, zorder=3)
for n, t, s, u in cost:
    left = n == "RoBERTa"
    xt, ha = (t / 1.12, "right") if left else (t * 1.12, "left")
    ax.text(xt, s, f"{n}  {s:.3f}" if not left else f"{n}  {s:.3f}", ha=ha, va="center", fontsize=8, color=TEXT)
    ax.text(xt, u, f"{u:.3f}", ha=ha, va="center", fontsize=8, color=TEXT)
ax.set_xlim(2.5, 900)
ax.set_xticks([8, 21, 272], ["8", "21", "272"])
ax.minorticks_off()
ax.set_xlabel("Training time on one NVIDIA T4 (minutes, log scale)")
ax.set_ylabel("Macro-F1")
ax.set_ylim(0.45, 1.02)
ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.12))
ax.set_title("Figure 3. 34× the training time buys in-distribution accuracy,\nnot robustness",
             loc="left", fontsize=11, color=TEXT, pad=26)
save(fig, "fig3_cost_vs_robustness")
print("wrote", sorted(p.name for p in OUT.iterdir()))
