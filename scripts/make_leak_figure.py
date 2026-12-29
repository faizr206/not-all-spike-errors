"""Learnable-leak LIF figure for the summary report.

Outputs (into report/image/):
  leak_five_ops.png - (a) five-op dose response of the learnable-leak SHD LIF
                      MLP; (b) deletion/uniform-insertion for fixed vs learned
                      leak (the insertion side of the asymmetry shrinks).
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

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

OP_STYLE = {
    "deletion": ("Deletion (uniform)", "#4878a8", "-"),
    "insertion": ("Insertion (uniform)", "#c2504b", "-"),
    "swap_uniform": ("Swap (rate-preserving)", "#777777", "--"),
    "ins_proportional": ("Insertion (rate-proportional)", "#2e8b57", "-"),
    "del_countmatched": ("Deletion (count-matched)", "#e6952f", "--"),
}


def load_ops(path):
    """op -> level -> mean accuracy (averaged over repeats)."""
    data = defaultdict(lambda: defaultdict(list))
    for row in csv.DictReader(open(path)):
        data[row["op"]][float(row["level"])].append(float(row["accuracy_mean"]))
    return {
        op: {lv: float(np.mean(accs)) for lv, accs in sorted(levels.items())}
        for op, levels in data.items()
    }


leak = load_ops(f"{ROOT}/results/shd_matched_lif_mlp_leak/asymmetry_analysis/asymmetry_summary.csv")
fixed = load_ops(f"{ROOT}/results/shd_matched_lif_mlp/asymmetry_analysis/asymmetry_summary.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))

# (a) five operations, learnable-leak model
for op, (label, color, ls) in OP_STYLE.items():
    levels = sorted(leak[op])
    accs = [leak[op][lv] for lv in levels]
    ax1.plot(levels, accs, ls, color=color, marker="o", ms=3.5, label=label)
ax1.axhline(0.05, color="k", lw=0.8, alpha=0.5)
ax1.text(0.505, 0.062, "chance", fontsize=7.5, alpha=0.7, ha="right")
ax1.set_xlabel("edit budget $p$")
ax1.set_ylabel("test accuracy")
ax1.set_ylim(-0.02, 0.78)
ax1.set_title("(a) learnable-leak MLP (clean 0.699, trained $\\bar{\\beta}\\approx$ 0.95)", fontsize=9)
ax1.legend(fontsize=7.2, loc="lower left", framealpha=0.95)

# (b) deletion + uniform insertion, fixed vs learned leak
for op, marker in (("deletion", "o"), ("insertion", "s")):
    label, color, _ = OP_STYLE[op]
    for model, data, alpha in (("fixed $\\beta$=0.9", fixed, 0.45), ("learned $\\beta$=0.95", leak, 1.0)):
        levels = sorted(data[op])
        accs = [data[op][lv] for lv in levels]
        ax2.plot(
            levels,
            accs,
            "-" if op == "deletion" else "--",
            color=color,
            marker=marker,
            ms=3.5,
            alpha=alpha,
            label=f"{label} — {model}",
        )
ax2.axhline(0.05, color="k", lw=0.8, alpha=0.5)
ax2.text(0.505, 0.062, "chance", fontsize=7.5, alpha=0.7, ha="right")
ax2.set_xlabel("edit budget $p$")
ax2.set_ylabel("test accuracy")
ax2.set_ylim(-0.02, 0.78)
ax2.set_title("(b) insertion damage is buffered; deletion barely moves", fontsize=9)
ax2.legend(fontsize=7.2, loc="lower left", framealpha=0.95)

fig.tight_layout()
fig.savefig(f"{IMG}/leak_five_ops.png", dpi=200)
print(f"wrote {IMG}/leak_five_ops.png")
