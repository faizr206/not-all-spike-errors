"""Cross-family depth replication figure (summary_report.tex, Section depthtransfer).

Joins <family>_matched_lif_mlp{,_w512_d3,_w512_d4}/asymmetry_analysis_sweep/ across the seven
non-imbalanced families and plots, at all-layer scope:
  (a) proportional-insertion centered cosine at p=0.5 vs depth, against the collapse cosine c*;
  (b) family-mean logit slope vs depth at p=0.3 and p=0.5 (the ceiling signature);
  (c) accuracy retention vs depth for deletion vs proportional insertion.
"""

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report", "image", "sum_depth_transfer.png")

FAMILIES = {
    "SHD": ("shd_matched_lif_mlp", "shd_matched_lif_mlp_w512_d3", "shd_matched_lif_mlp_w512_d4"),
    "HAR": ("har_matched_lif_mlp", "har_matched_lif_mlp_w512_d3", "har_matched_lif_mlp_w512_d4"),
    "gas drift": ("gasdrift_matched_lif_mlp", "gasdrift_matched_lif_mlp_w512_d3", "gasdrift_matched_lif_mlp_w512_d4"),
    "hyd. leak": ("hydraulic_leak_matched_lif_mlp", "hydraulic_leak_matched_lif_mlp_w512_d3", "hydraulic_leak_matched_lif_mlp_w512_d4"),
    "hyd. stable": ("hydraulic_stable_matched_lif_mlp", "hydraulic_stable_matched_lif_mlp_w512_d3", "hydraulic_stable_matched_lif_mlp_w512_d4"),
    "hyd. accumulator": ("hydraulic_accum_matched_lif_mlp", "hydraulic_accum_matched_lif_mlp_w512_d3", "hydraulic_accum_matched_lif_mlp_w512_d4"),
    "hyd. cooler": ("hydraulic_cooler_matched_lif_mlp", "hydraulic_cooler_matched_lif_mlp_w512_d3", "hydraulic_cooler_matched_lif_mlp_w512_d4"),
}
DEPTHS = (2, 3, 4)
COLLAPSE_COSINE = 0.74  # global c* from the cosine-accuracy law (summary_report.tex, sec:cosinelaw)


def read_family(dirs):
    """Return dicts keyed by depth: clean acc, and per-op {level: (acc, slope, cosine)}."""
    clean, ops = {}, {}
    for depth, run in zip(DEPTHS, dirs):
        sweep = os.path.join(RESULTS, run, "asymmetry_analysis_sweep")
        meta = json.load(open(os.path.join(sweep, "asymmetry_meta.json")))
        clean[depth] = meta["clean_accuracy"]
        ops[depth] = {}
        with open(os.path.join(sweep, "asymmetry_summary.csv")) as f:
            for r in csv.DictReader(f):
                if r["scope"] != "all":
                    continue
                ops[depth][(r["op"], float(r["level"]))] = (
                    float(r["accuracy_mean"]),
                    float(r["logit_slope_mean"]),
                    float(r["cosine_centered_mean"]),
                )
    return clean, ops


def series(clean, ops, op, level):
    """Per-family accuracy, slope, cosine, retention series over depths."""
    acc = [ops[d][(op, level)][0] for d in DEPTHS]
    return acc, [ops[d][(op, level)][1] for d in DEPTHS], [ops[d][(op, level)][2] for d in DEPTHS], \
        [100.0 * a / clean[d] for a, d in zip(acc, DEPTHS)]


def main():
    data = {name: read_family(dirs) for name, dirs in FAMILIES.items()}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    colors = plt.cm.tab10.colors

    # (a) proportional-insertion cosine at p=0.5 vs depth
    ax = axes[0]
    for i, (name, (_, ops)) in enumerate(data.items()):
        cos = [ops[d][("ins_proportional", 0.5)][2] for d in DEPTHS]
        ax.plot(DEPTHS, cos, "o-", color=colors[i % 10], label=name, lw=1.4, ms=5)
    mean_cos = [sum(ops[d][("ins_proportional", 0.5)][2] for _, (_, ops) in data.items()) / len(data) for d in DEPTHS]
    ax.plot(DEPTHS, mean_cos, "o-", color="black", lw=3.0, label="family mean")
    ax.axhline(COLLAPSE_COSINE, color="gray", ls="--", lw=1.2)
    ax.text(2.02, COLLAPSE_COSINE + 0.012, r"collapse cosine $c^{*}=0.74$", fontsize=9, color="gray")
    ax.set_xlabel("depth")
    ax.set_ylabel(r"centered cosine $c$ (prop. insertion, $p=0.5$)")
    ax.set_title("(a) insertion cosine falls toward the collapse point")
    ax.set_xticks(list(DEPTHS))

    # (b) family-mean logit slope vs depth at p=0.3 and p=0.5
    ax = axes[1]
    for level, style, color in ((0.3, "o-", "tab:green"), (0.5, "s-", "tab:red")):
        means = [sum(ops[d][(op, level)][1] for _, (_, ops) in data.items() for op in ("ins_proportional",)) / len(data)
                 for d in DEPTHS]
        ax.plot(DEPTHS, means, style, color=color, lw=2.2, ms=6, label=rf"$p={level}$")
    ax.set_xlabel("depth")
    ax.set_ylabel("family-mean insertion logit slope")
    ax.set_title("(b) linear regime closes with depth (ceiling)")
    ax.set_xticks(list(DEPTHS))
    ax.legend()

    # (c) retention vs depth: deletion vs proportional insertion
    ax = axes[2]
    for i, (name, (clean, ops)) in enumerate(data.items()):
        del_acc, _, _, del_ret = series(clean, ops, "deletion", 0.5)
        ins_acc, _, _, ins_ret = series(clean, ops, "ins_proportional", 0.5)
        ax.plot(DEPTHS, del_ret, "-", color=colors[i % 10], lw=0.8, alpha=0.45)
        ax.plot(DEPTHS, ins_ret, "--", color=colors[i % 10], lw=0.8, alpha=0.45)
        ax.plot(DEPTHS[-1], del_ret[-1], ".", color=colors[i % 10], ms=6)
    def mean_retention(op):
        per_family = [series(c, o, op, 0.5)[3] for c, o in data.values()]
        return [sum(f[i] for f in per_family) / len(per_family) for i in range(len(DEPTHS))]

    del_mean = mean_retention("deletion")
    ins_mean = mean_retention("ins_proportional")
    ax.plot(DEPTHS, del_mean, "o-", color="black", lw=3.0, label="deletion (mean)")
    ax.plot(DEPTHS, ins_mean, "s--", color="black", lw=2.0, label="prop. insertion (mean)")
    ax.axhline(100.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel("depth")
    ax.set_ylabel("accuracy retention vs. clean (p=0.5, %)")
    ax.set_title("(c) deletion degrades gently, insertion does not")
    ax.set_xticks(list(DEPTHS))
    ax.legend(loc="lower left")

    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower left", ncol=2)
    fig.suptitle(r"Depth $\times$ gain law beyond SHD (seven families, all-layer edits, two repeats)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
