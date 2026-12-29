"""Summary figure: deletion vs. insertion vs. rate-proportional insertion asymmetry
across every dataset and both tested neurons (LIF and BRF).

One plot, one row per dataset x neuron family (standard operating point: depth-2 /
default-width matched models, all-layer scope edits), showing the relative test
accuracy (0 = chance, 1 = clean) at p = 0.5 for the three headline operations.

Inputs
  results/asymmetry_sweep_summary/all_experiments_scope_all.csv
  results/rot_mnist_asymmetry_sweep_summary/all_experiments_scope_all.csv
  results/balanced_rescore/balanced_vs_overall.csv   (imbalanced families)

Output
  report/image/sum_asymmetry_all_datasets_lif_brf.png
"""
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
IMG = f"{ROOT}/report/image"
LEVEL = 0.5
OPS = ["deletion", "ins_proportional", "insertion"]

OP_COLORS = {  # consistent with run_asymmetry_sweep.py
    "deletion": "tab:blue",
    "insertion": "tab:red",
    "ins_proportional": "tab:orange",
}
OP_LABELS = {
    "deletion": "Deletion (uniform)",
    "ins_proportional": "Insertion (rate-proportional)",
    "insertion": "Insertion (uniform)",
}

plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})

# ---------------------------------------------------------------------------
# Load the sweep tables
# ---------------------------------------------------------------------------
acc = defaultdict(dict)  # source -> (experiment, level, op) -> accuracy
clean = {}


def load_sweep(path, source):
    for r in csv.DictReader(open(path)):
        if r["scope"] != "all" and source != "balanced":
            continue
        key = (r["experiment"], float(r["level"]), r["op"])
        acc[source][key] = float(r["accuracy_mean"])
        if r["experiment"] not in clean:
            clean[r["experiment"]] = float(r["clean_accuracy"])


load_sweep(f"{ROOT}/results/asymmetry_sweep_summary/all_experiments_scope_all.csv", "main")
load_sweep(f"{ROOT}/results/rot_mnist_asymmetry_sweep_summary/all_experiments_scope_all.csv", "rot")

# Balanced-accuracy rescore for the two imbalanced families (class-weighted models,
# depth 2): overall accuracy is masked by the majority-class artifact, so the fair
# reading uses balanced accuracy (report Section 7).
bal_acc = defaultdict(dict)
bal_clean = {}
for r in csv.DictReader(open(f"{ROOT}/results/balanced_rescore/balanced_vs_overall.csv")):
    if r["weighting"] != "balanced" or r["depth"] != "2":
        continue
    key = (r["experiment"], float(r["level"]), r["op"])
    bal_acc[key] = float(r["balanced_accuracy_mean"])
    bal_clean[r["experiment"]] = float(r["clean_balanced_accuracy"])


def get_acc(source, exp, op):
    if source == "balanced":
        return bal_acc[(exp, LEVEL, op)]
    return acc[source][(exp, LEVEL, op)]


# ---------------------------------------------------------------------------
# Row spec: one row per dataset x neuron family at the standard operating point.
# (label, source, experiment, chance, imbalanced)
# ---------------------------------------------------------------------------
LIF_ROWS = [
    ("SHD (MLP)", "main", "shd_matched_lif_mlp", 0.05, False),
    ("SSC (MLP)", "main", "ssc_matched_lif_mlp", 1 / 35, False),
    ("DVS Gesture T16 (VGG)", "main", "dvsgesture_matched_lif", 1 / 11, False),
    ("DVS Gesture T100 (VGG)", "main", "dvsgesture_matched_lif_t100", 1 / 11, False),
    ("DVS Gesture T16 (flat MLP)", "main", "dvsgesture_matched_lif_mlp", 1 / 11, False),
    ("CIFAR10-DVS (CNN)", "main", "cifar10dvs_lif", 0.10, False),
    ("UCI HAR (MLP)", "main", "har_matched_lif_mlp", 1 / 6, False),
    ("MIT-BIH (MLP, class-wtd.)$^\\dagger$", "balanced", "mitbih_matched_lif_mlp_balanced", 0.25, True),
    ("Gas drift (MLP)", "main", "gasdrift_matched_lif_mlp", 1 / 6, False),
    ("Hydraulic cooler", "main", "hydraulic_cooler_matched_lif_mlp", 1 / 3, False),
    ("Hydraulic leakage", "main", "hydraulic_leak_matched_lif_mlp", 1 / 3, False),
    ("Hydraulic stable flag", "main", "hydraulic_stable_matched_lif_mlp", 0.5, False),
    ("Hydraulic accumulator", "main", "hydraulic_accum_matched_lif_mlp", 0.25, False),
    ("Hydraulic valve (class-wtd.)$^\\dagger$", "balanced", "hydraulic_valve_matched_lif_mlp_balanced", 0.25, True),
    ("rot-MNIST Reversal", "rot", "rev_mnist_matched_lif_mlp", 0.25, False),
    ("rot-MNIST OddCount", "rot", "odd_mnist_matched_lif_mlp", 0.25, False),
]
BRF_ROWS = [
    ("SHD (MLP)", "main", "shd_matched_brf_mlp", 0.05, False),
    ("SSC (MLP)", "main", "ssc_matched_brf_mlp", 1 / 35, False),
    ("DVS Gesture T16 (VGG)", "main", "dvsgesture_matched_brf", 1 / 11, False),
    ("DVS Gesture T100 (VGG)", "main", "dvsgesture_matched_brf_t100", 1 / 11, False),
    ("CIFAR10-DVS (CNN)", "main", "cifar10dvs_brf_original_style", 0.10, False),
]

n_lif = len(LIF_ROWS)
rows = LIF_ROWS + BRF_ROWS
n = len(rows)

fig, ax = plt.subplots(figsize=(9.0, 5.9))
ax.grid(axis="x")
ys = np.arange(n)[::-1].astype(float)

printed = []
for (label, source, exp, chance, imbalanced), y in zip(rows, ys):
    rel = {}
    for op in OPS:
        a = get_acc(source, exp, op)
        cl = bal_clean[exp] if source == "balanced" else clean[exp]
        rel[op] = (a - chance) / (cl - chance)
        printed.append((label.replace("$\\dagger$", ""), op, a, cl, rel[op]))
    # span line deletion <-> uniform insertion
    ax.plot(
        [rel["deletion"], rel["insertion"]],
        [y, y],
        color="0.82",
        lw=1.6,
        zorder=1,
        solid_capstyle="round",
    )
    for op in OPS:
        fc = "white" if imbalanced else OP_COLORS[op]
        ax.plot(
            rel[op],
            y,
            marker="o" if op == "deletion" else ("^" if op == "ins_proportional" else "s"),
            ms=6.5,
            mfc=fc,
            mec=OP_COLORS[op],
            mew=1.4,
            ls="",
            zorder=3,
        )

# group separator + group labels (row i sits at y = n-1-i; LIF block on top).
# Labels go on the right edge, clear of the long y-tick labels.
sep_y = n - n_lif - 0.5
ax.axhline(sep_y, color="0.35", lw=1.0)
ax.text(
    1.012,
    (n - 1 + (sep_y + 0.5)) / 2,
    "LIF",
    transform=ax.get_yaxis_transform(),
    ha="left",
    va="center",
    fontweight="bold",
    fontsize=12,
)
ax.text(
    1.012,
    (sep_y - 0.5) / 2,
    "BRF",
    transform=ax.get_yaxis_transform(),
    ha="left",
    va="center",
    fontweight="bold",
    fontsize=12,
)

ax.axvline(0.0, color="0.45", lw=0.8, ls=":", zorder=0)
ax.axvline(1.0, color="0.2", lw=0.9, ls="--", zorder=0)
ax.text(1.0, n - 0.25, " clean", ha="left", va="top", fontsize=9, color="0.25")
ax.text(0.0, n - 0.25, " chance", ha="left", va="top", fontsize=9, color="0.45")

# annotate the one inverted ordering (OddCount count attack, y = 5)
odd_y = ys[n_lif - 1]
ax.text(
    0.30,
    odd_y,
    "ordering inverted: rate-prop. insertion $<$ deletion (count attack)",
    fontsize=8.5,
    color="0.3",
    va="center",
)

ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in rows], fontsize=10.5)
ax.set_ylim(-0.8, n - 0.2)
ax.set_xlim(-0.04, 1.12)
ax.set_xlabel(r"relative test accuracy after the edit at $p=0.5$   (0 = chance, 1 = clean)")
ax.tick_params(axis="y", length=0)

handles = [
    plt.Line2D([], [], color=OP_COLORS["deletion"], marker="o", ls="", ms=6.5, label="Deletion (unif.)"),
    plt.Line2D([], [], color=OP_COLORS["ins_proportional"], marker="^", ls="", ms=6.5, label="Insertion (rate-prop.)"),
    plt.Line2D([], [], color=OP_COLORS["insertion"], marker="s", ls="", ms=6.5, label="Insertion (uniform)"),
    plt.Line2D([], [], color="0.4", marker="o", mfc="white", ls="", ms=6.5, label=r"imbalanced$^\dagger$ (balanced acc.)"),
]
ax.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=4,
    fontsize=8.5,
    frameon=False,
    columnspacing=0.8,
    handletextpad=0.3,
)

fig.subplots_adjust(left=0.245, right=0.945, top=0.9, bottom=0.09)
fig.savefig(f"{IMG}/sum_asymmetry_all_datasets_lif_brf.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# console table for caption writing
# ---------------------------------------------------------------------------
print(f"{'row':<32} {'op':<16} {'acc':>7} {'clean':>7} {'rel':>7}")
for label, op, a, cl, rel in printed:
    print(f"{label:<32} {op:<16} {a:7.3f} {cl:7.3f} {rel:7.3f}")
print("figure written")
