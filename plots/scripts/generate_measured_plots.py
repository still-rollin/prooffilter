"""Regenerate the paper figures from the MEASURED results (2026-08 audit).

Data sources:
  - evals/prover_loop_seeded.py       (N=67, 1:30 SNR, 5 seeds)  -> fig: survival bars
  - evals/prover_loop_depth_width.py  (1:50 SNR, 5 seeds)        -> figs: depth, beam width

Outputs PDF (for LaTeX) + PNG (for preview) into plots/.
Run from repo root:  python plots/scripts/generate_measured_plots.py
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.size"] = 13
plt.rcParams["axes.labelsize"] = 13
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 11
plt.rcParams["axes.linewidth"] = 1.1
plt.rcParams["legend.frameon"] = False

# Colorblind-safe palette (ColorBrewer Dark2; validator-checked)
C_BASE = "#d95f02"   # orange  — Baseline
C_GREEDY = "#7570b3" # purple  — Neural Greedy
C_PF = "#1b9e77"     # teal    — ProofFilter
C_INK = "#333333"

OUT = os.path.join(os.path.dirname(__file__), "..")


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_INK)
    ax.tick_params(colors=C_INK, width=1.1, length=4)
    ax.yaxis.grid(True, linestyle="--", color="#E0E0E0", alpha=0.8, zorder=0)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote plots/{name}.pdf/.png")


def plot_survival_bars():
    """Grouped bars: step-1 recovery and depth-4 survival (N=438, DeepSeek proofs, 1:30 SNR + cross-theorem distractors, 5 seeds). V9 bar shows the inversion finding."""
    systems = ["Baseline\n(Vanilla)", "ProofFilter\n(V5+CCP)", "ProofFilter\n(V9+CCP)"]
    colors = [C_BASE, C_PF, C_GREEDY]
    step1 = [13.5, 56.0, 1.8]
    step1_err = [1.7, 1.0, 0]
    surv4 = [0.1, 21.5, 0.2]
    surv4_err = [0.1, 0.5, 0]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style_axes(ax)
    x = np.arange(3)
    w = 0.34
    b1 = ax.bar(x - w / 2, step1, w, yerr=step1_err, capsize=3, color=colors,
                edgecolor="white", linewidth=2, zorder=3, alpha=0.55)
    b2 = ax.bar(x + w / 2, surv4, w, yerr=surv4_err, capsize=3, color=colors,
                edgecolor="white", linewidth=2, zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=10.5, fontweight="bold", color=C_INK)
    ax.set_xticks(x)
    ax.set_xticklabels(systems)
    ax.set_ylabel("Ground-truth path survival (%)")
    ax.set_ylim(0, 72)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc="#999999", alpha=0.55),
               plt.Rectangle((0, 0), 1, 1, fc="#999999")],
              ["Step-1 recovery", "Depth-4 survival"], loc="upper left")
    save(fig, "survival_measured")


def plot_depth_survival():
    """Path survival vs depth at 1:50 SNR, N=438 (n shrinks with depth)."""
    depths = [1, 2, 4, 6, 8]
    ns = [438, 437, 355, 240, 149]
    base = [7.0, 0.5, 0.0, 0.0, 0.0]
    base_err = [1.0, 0.3, 0.0, 0.0, 0.0]
    pf = [55.9, 38.9, 25.5, 15.0, 8.5]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style_axes(ax)
    ax.errorbar(depths, base, yerr=base_err, color=C_BASE, linestyle="--", linewidth=2,
                marker="o", markersize=8, capsize=3, zorder=3, label="Vanilla")
    ax.plot(depths, pf, color=C_PF, linewidth=2, marker="s", markersize=8,
            zorder=4, label="ProofFilter (V5+CCP)")
    for d, v in zip(depths, pf):
        ax.annotate(f"{v:.1f}%", xy=(d, v), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=10.5, fontweight="bold", color=C_PF)
    ax.set_xticks(depths)
    ax.set_xticklabels([f"{d}\n(n={n})" for d, n in zip(depths, ns)])
    ax.set_xlabel("Search depth (theorems with ≥ d proof steps)")
    ax.set_ylabel("Path survival (%)")
    ax.set_ylim(-3, 72)
    ax.legend(loc="upper right")
    save(fig, "path_survival_measured")


def plot_beam_width():
    """Survival@4 vs beam width at 1:50 SNR, N=438: ProofFilter is width-invariant."""
    widths = [4, 8, 16, 32]
    base = [0.0, 0.1, 0.8, 15.8]
    base_err = [0.0, 0.1, 0.3, 1.1]
    pf = [26.0, 32.7, 32.7, 32.7]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style_axes(ax)
    ax.errorbar(widths, base, yerr=base_err, color=C_BASE, linestyle="--", linewidth=2,
                marker="o", markersize=8, capsize=3, zorder=3, label="Vanilla")
    ax.plot(widths, pf, color=C_PF, linewidth=2, marker="s", markersize=8,
            zorder=4, label="ProofFilter (V5+CCP)")
    ax.annotate("near-invariant: one widening step (4\u21928)\nrecovers GT out-ranked by distractors",
                xy=(16, 32.7), xytext=(7, 40), fontsize=10, color=C_PF,
                arrowprops=dict(arrowstyle="-", color=C_PF, lw=1))
    ax.annotate("recovers only by keeping\n32/51 candidates (~8x kernel cost)",
                xy=(32, 15.8), xytext=(15, 5), fontsize=10, color=C_BASE, ha="left",
                arrowprops=dict(arrowstyle="-", color=C_BASE, lw=1))
    ax.set_xscale("log", base=2)
    ax.set_xticks(widths)
    ax.set_xticklabels([str(w) for w in widths])
    ax.set_xlabel("Beam width W")
    ax.set_ylabel("Depth-4 path survival (%)")
    ax.set_ylim(-3, 52)
    ax.legend(loc="upper left")
    save(fig, "beam_width_measured")


if __name__ == "__main__":
    plot_survival_bars()
    plot_depth_survival()
    plot_beam_width()
