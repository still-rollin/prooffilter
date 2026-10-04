"""Generate paper figures from real, already-verified numbers.

Every value here is copied from paper/main.tex's tables (Table 1/2/3)
and the confirmed evals/ablate_replay_selection.py run -- nothing here is
newly measured or invented, this script just visualizes existing results.

Usage: source v2env/bin/activate && python paper/figs/make_plots.py
Writes: paper/figs/{replay_audit,stage_ablation,kernel_survival}.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---------------------------------------------------------------------------
# Figure 1: Table 1 -- replay audit over realistic candidate pools
# ---------------------------------------------------------------------------
labels = ["Baseline\n(first-4)", "Symbolic-\nonly", "ProofFilter\n(guard off)",
          "ProofFilter\n+Guard", "Oracle\n(ceiling)"]
solve = [12.1, 14.4, 71.8, 55.8, 79.0]
err = [1.8, 1.0, 0.3, 0.7, 0.0]
colors = ["#9e9e9e", "#9e9e9e", "#1b5e20", "#2e7d32", "#455a64"]

fig, ax = plt.subplots(figsize=(6.0, 3.2))
x = np.arange(len(labels))
bars = ax.bar(x, solve, yerr=err, capsize=4, color=colors, width=0.6,
              error_kw={"linewidth": 1.2})
for xi, v in zip(x, solve):
    ax.text(xi, v + 2.3, f"{v:.1f}%", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Kernel solve rate")
ax.set_ylim(0, 90)
ax.yaxis.set_major_formatter(lambda v, _: f"{int(v)}%")
ax.set_title("Replay audit: solve rate on realistic candidate pools\n"
              "(mean over 3 seeds, error bars = SD)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "replay_audit.pdf"))
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: stage ablation -- solve rate and recall by configuration
# ---------------------------------------------------------------------------
configs = ["Baseline", "Symbolic-\nonly", "ProofFilter\n(guard off)",
           "ProofFilter\n+Guard"]
kernel_solve = [12.1, 14.4, 71.8, 55.8]
gen_recall = [13.2, 15.1, 89.6, 64.6]

fig, ax = plt.subplots(figsize=(6.2, 3.4))
xw = np.arange(len(configs))
w = 0.35
b1 = ax.bar(xw - w/2, kernel_solve, w, label="Kernel solve rate", color="#2e7d32")
b2 = ax.bar(xw + w/2, gen_recall, w, label="Generator recall", color="#7cb342")
for xi, v in zip(xw - w/2, kernel_solve):
    ax.text(xi, v + 2, f"{v:.1f}", ha="center", fontsize=8)
for xi, v in zip(xw + w/2, gen_recall):
    ax.text(xi, v + 2, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(xw)
ax.set_xticklabels(configs)
ax.set_ylabel("Percent")
ax.set_ylim(0, 100)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Stage ablation: adding the symbolic guard on top of the\n"
              "scorer trades quality for the efficiency in Sec.\\,3.4",
              fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "stage_ablation.pdf"))
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: Table 2 (kernel-verified) + Table 3 (path survival), side by side
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

k_labels = ["Baseline", "Symbolic-\nonly", "V5+CCP", "V9-v4+CCP"]
k_solve = [10.0, 13.4, 12.8, 17.8]
k_err = [1.0, 1.2, 0.3, 0.3]
k_colors = ["#9e9e9e", "#9e9e9e", "#558b2f", "#1b5e20"]
ax = axes[0]
xb = np.arange(len(k_labels))
ax.bar(xb, k_solve, yerr=k_err, capsize=3, color=k_colors, width=0.6)
ax.set_xticks(xb)
ax.set_xticklabels(k_labels, fontsize=8)
ax.set_ylabel("Solve rate")
ax.set_ylim(0, 20)
ax.set_title("Kernel-verified\nselection (N=241)", fontsize=9)

s_labels = ["Baseline", "Symbolic-\nonly", "V5+CCP", "V9-v4+CCP"]
step1 = [12.9, 19.3, 83.2, 92.4]
step1_err = [4.3, 3.5, 1.0, 1.9]
depth4 = [0.0, 0.0, 35.6, 53.1]
depth4_err = [0.0, 0.0, 3.8, 1.7]
ax = axes[1]
xs = np.arange(len(s_labels))
w = 0.35
ax.bar(xs - w/2, step1, w, yerr=step1_err, capsize=3, label="Step-1 recovery",
       color="#7cb342")
ax.bar(xs + w/2, depth4, w, yerr=depth4_err, capsize=3, label="Depth-4 survival",
       color="#1b5e20")
ax.set_xticks(xs)
ax.set_xticklabels(s_labels, fontsize=8)
ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=7, loc="upper left")
ax.set_title("Path survival under\nadversarial noise (N=87,\nheld out from V9-v4 training)", fontsize=9)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "kernel_survival.pdf"))
plt.close(fig)

print("Wrote replay_audit.pdf, stage_ablation.pdf, kernel_survival.pdf to", OUT)
