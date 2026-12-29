"""Generate LIF-only summary figures for the summary report.

Outputs (into report/image/):
  sum_lif_shuffle_datasets.png      - clean vs full-shuffle accuracy, LIF models across datasets
  sum_lif_cross_dataset_dose.png    - deletion/insertion dose response per dataset + cosine-accuracy
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
IMG = f"{ROOT}/report/image"

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

# ---------------------------------------------------------------------------
# Figure 1: full-sequence spike shuffle across datasets (LIF networks)
# ---------------------------------------------------------------------------
shuffle = [
    ("CIFAR-10\n(CNN)", 0.9008, 0.8789),
    ("CIFAR10-DVS\n(CNN)", 0.5630, 0.4029),
    ("SHD\n(MLP)", 0.6992, 0.5544),
    ("SSC\n(MLP)", 0.5840, 0.2230),
    ("DVS Gesture\nT=16 (CNN)", 0.8785, 0.7118),
    ("DVS Gesture\nT=100 (CNN)", 0.9375, 0.8347),
]

fig, ax = plt.subplots(figsize=(7.4, 3.4))
x = np.arange(len(shuffle))
w = 0.38
clean = [d[1] for d in shuffle]
shuf = [d[2] for d in shuffle]
ax.bar(x - w / 2, clean, w, label="clean", color="#4878a8")
ax.bar(x + w / 2, shuf, w, label="shuffled", color="#c2504b")
for xi, (name, c, s) in zip(x, shuffle):
    ax.text(xi - w / 2, c + 0.015, f"{c:.2f}", ha="center", fontsize=8)
    ax.text(xi + w / 2, s + 0.015, f"{s:.2f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(
    [f"{d[0]}\nretained {d[2] / d[1] * 100:.0f}%" for d in shuffle], fontsize=8
)
ax.tick_params(axis="x", pad=4)
ax.set_ylabel("test accuracy")
ax.set_ylim(0, 1.02)
ax.set_title("LIF networks under full spike-order shuffling (spike counts preserved)")
ax.legend(loc="lower center", ncol=2, framealpha=0.95, bbox_to_anchor=(0.5, 0.72))
fig.tight_layout()
fig.savefig(f"{IMG}/sum_lif_shuffle_datasets.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: cross-dataset insertion/deletion dose response + cosine-accuracy
# ---------------------------------------------------------------------------
rows = list(csv.DictReader(open(f"{ROOT}/results/asymmetry_sweep_summary/all_experiments_scope_all.csv")))
lif_rows = [r for r in rows if r["neuron"] == "lif" and r["scope"] == "all"]

# Panel (b) is defined over the 14 event/static-dataset LIF experiments of the
# original 55-experiment sweep (report Section 7: "210 LIF edit conditions").
# Pin the set explicitly so re-running this script stays consistent with the
# report caption as newer (temporal/hydraulic/gas-drift) experiments are added
# to the sweep CSV.
EVENT_LIF_EXPERIMENTS = {
    "shd_matched_lif_mlp",
    *(f"shd_matched_lif_mlp_w{w}_d{d}" for w in (256, 512, 1024) for d in (2, 3, 4)),
    "ssc_matched_lif_mlp",
    "dvsgesture_matched_lif",
    "dvsgesture_matched_lif_t100",
    "cifar10dvs_lif",
}
panel_b_rows = [r for r in lif_rows if r["experiment"] in EVENT_LIF_EXPERIMENTS]

datasets = [
    ("shd_matched_lif_mlp", "SHD (MLP)", "tab:blue", "o"),
    ("ssc_matched_lif_mlp", "SSC (MLP)", "tab:green", "s"),
    ("dvsgesture_matched_lif", "DVS Gesture T=16 (CNN)", "tab:orange", "^"),
    ("cifar10dvs_lif", "CIFAR10-DVS (CNN)", "tab:red", "D"),
]
levels = [0.1, 0.3, 0.5]


def acc(exp, op, level):
    for r in lif_rows:
        if r["experiment"] == exp and r["op"] == op and abs(float(r["level"]) - level) < 1e-9:
            return float(r["accuracy_mean"])
    return None


fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

# panel (a): dose response
ax = axes[0]
for exp, label, color, marker in datasets:
    clean_acc = next(float(r["clean_accuracy"]) for r in lif_rows if r["experiment"] == exp)
    ps = [0.0] + levels
    d = [clean_acc] + [acc(exp, "deletion", p) for p in levels]
    i = [clean_acc] + [acc(exp, "insertion", p) for p in levels]
    ax.plot(ps, d, linestyle="--", color=color, marker=marker, markersize=4, linewidth=1.4, label=f"{label} — del.")
    ax.plot(ps, i, linestyle="-", color=color, marker=marker, markersize=4, linewidth=1.4, label=f"{label} — ins.")
ax.axhline(0.10, color="0.55", linewidth=0.8, linestyle=":")
ax.text(0.405, 0.115, "SHD/CIFAR10-DVS chance", fontsize=7, color="0.35")
ax.set_xlabel("edit budget $p$ (fraction of existing spikes)")
ax.set_ylabel("test accuracy")
ax.set_title("(a) deletion vs.\\ insertion, matched budgets".replace("\\", ""))
ax.set_ylim(0, 1.0)

# panel (b): direction preservation vs accuracy (all LIF conditions)
ax = axes[1]
xs, ys = [], []
for r in panel_b_rows:
    xs.append(float(r["cosine_centered_mean"]))
    ys.append(float(r["accuracy_mean"]))
ax.scatter(xs, ys, s=12, alpha=0.55, color="#4878a8", edgecolors="none")
rho = np.corrcoef(xs, ys)[0, 1]
# fit line
z = np.polyfit(xs, ys, 1)
xf = np.linspace(min(xs), max(xs), 50)
ax.plot(xf, np.polyval(z, xf), color="#c2504b", linewidth=1.2)
ax.set_xlabel("code-direction preservation (centered cosine of readout rates)")
ax.set_ylabel("test accuracy")
ax.set_title(f"(b) direction predicts accuracy (LIF: r = {rho:.2f}, n = {len(xs)})")
fig.suptitle("LIF networks across datasets: two robustness regimes", y=1.0, fontsize=11)

# shared legend below
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.10))
fig.tight_layout()
fig.savefig(f"{IMG}/sum_lif_cross_dataset_dose.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("pearson r (LIF cosine vs accuracy):", rho, "n =", len(xs))
print("figures written")
