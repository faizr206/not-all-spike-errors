"""Cross-experiment correlation figure: what sets the size of the insertion-deletion asymmetry?

Joins the per-experiment threshold-slack census (results/*/threshold_slack/slack_stats.csv)
with the five-operation sweep summary (results/asymmetry_sweep_summary/derived_per_experiment.csv)
and produces report/image/sum_slack_gap_correlation.png:

  (a) asymmetry (del - ins acc @ p=0.5) vs median threshold slack   -- no reliable relationship
  (b) asymmetry vs insertion centered cosine                        -- the gap lives here
  (c) asymmetry vs deletion centered cosine                         -- saturated, no relationship
  (d) asymmetry (@ p=0.3) vs depth per family                       -- the variable that moves it

The unweighted MIT-BIH and hydraulic-valve models are drawn hollow: their gaps are masked by
the majority-class artifact (summary report Section 8) and they are excluded from the
"non-imbalanced" correlation annotations.
"""
import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
IMG = f"{ROOT}/report/image"

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

MASKED = {  # unweighted degenerate models: gap masked by majority-class artifact
    "mitbih_matched_lif_mlp",
    "mitbih_matched_lif_mlp_w512_d3",
    "mitbih_matched_lif_mlp_w512_d4",
    "hydraulic_valve_matched_lif_mlp",
    "hydraulic_valve_matched_lif_mlp_w512_d3",
    "hydraulic_valve_matched_lif_mlp_w512_d4",
}

FAMILIES = [  # prefix -> (label, color); order = legend order
    ("shd_matched_lif_mlp", "SHD (LIF)", "tab:blue"),
    ("shd_matched_brf_mlp", "SHD (BRF)", "tab:cyan"),
    ("har_matched_lif_mlp", "HAR", "tab:green"),
    ("gasdrift_matched_lif_mlp", "gas drift", "tab:olive"),
    ("hydraulic_leak_matched_lif_mlp", "hydr. leak", "tab:red"),
    ("hydraulic_accum_matched_lif_mlp", "hydr. accum.", "tab:purple"),
    ("hydraulic_cooler_matched_lif_mlp", "hydr. cooler", "tab:brown"),
    ("hydraulic_stable_matched_lif_mlp", "hydr. stable", "tab:pink"),
    ("mitbih_matched_lif_mlp", "MIT-BIH (unw., masked)", "0.45"),
    ("hydraulic_valve_matched_lif_mlp", "valve (unw., masked)", "0.45"),
]


def family_of(experiment):
    for prefix, label, color in FAMILIES:
        if experiment.startswith(prefix):
            return label, color
    return None, None


# --- load and join -----------------------------------------------------------
slack_frames = [pd.read_csv(f) for f in glob.glob(f"{ROOT}/results/*/threshold_slack/slack_stats.csv")]
slack = pd.concat(slack_frames, ignore_index=True)
agg = (
    slack.groupby("experiment")
    .agg(slack_median=("fire_median", "median"), marginal_frac=("marginal_frac", "mean"))
    .reset_index()
)

derived = pd.read_csv(f"{ROOT}/results/asymmetry_sweep_summary/derived_per_experiment.csv")
derived["depth"] = derived["depth"].fillna(2).astype(int)
m = derived.merge(agg, on="experiment", how="inner").dropna(
    subset=["gap_ins_minus_del_p0.5", "slack_median"]
)
m["family"], m["color"] = zip(*m["experiment"].map(family_of))
m = m.dropna(subset=["family"])
m["masked"] = m["experiment"].isin(MASKED)
m["gap5"] = m["gap_ins_minus_del_p0.5"]  # deletion - insertion accuracy (positive = ins. worse)
m["gap3"] = m["gap_ins_minus_del_p0.3"]

DEPTH_MARKERS = {2: "o", 3: "s", 4: "D"}


def scatter_panel(ax, xcol, ycol, xlab, ylab, title):
    for _, r in m.iterrows():
        ax.scatter(
            r[xcol],
            r[ycol],
            marker=DEPTH_MARKERS[int(r["depth"])],
            facecolor="none" if r["masked"] else r["color"],
            edgecolor=r["color"],
            s=42,
            linewidths=1.1,
            alpha=0.95,
        )
    ok = ~m["masked"]
    lines = []
    for sub, name in [(m, "all"), (m[ok], "non-imbal.")]:
        x, y = sub[xcol].to_numpy(float), sub[ycol].to_numpy(float)
        pr, pp = stats.pearsonr(x, y)
        sr, _ = stats.spearmanr(x, y)
        lines.append(f"{name}: r={pr:+.2f}, $\\rho$={sr:+.2f} (n={len(sub)})")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=10)
    return lines


def corr_line(xcol, ycol):
    out = []
    for sub, name in [(m, "all"), (m[~m["masked"]], "non-imbal.")]:
        x, y = sub[xcol].to_numpy(float), sub[ycol].to_numpy(float)
        pr, pp = stats.pearsonr(x, y)
        sr, _ = stats.spearmanr(x, y)
        out.append((name, pr, pp, sr))
    return out


fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.4))

# (a) gap vs slack
ax = axes[0, 0]
lines_a = scatter_panel(
    ax, "slack_median", "gap5",
    "median threshold slack (fire volley / $\\theta$)",
    "asymmetry: acc(del) $-$ acc(ins), $p=0.5$",
    "(a) asymmetry vs. slack: no reliable relation",
)
ax.axhline(0, color="0.6", linewidth=0.8, linestyle=":")
ax.text(
    0.03, 0.97, "\n".join(lines_a), transform=ax.transAxes, va="top", ha="left", fontsize=8,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.8"),
)
# depth marker legend inside (a)
from matplotlib.lines import Line2D

handles = [
    Line2D([], [], marker=DEPTH_MARKERS[d], linestyle="", markerfacecolor="0.7",
           markeredgecolor="0.3", markersize=6, label=f"depth {d}")
    for d in (2, 3, 4)
]
ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)

# (b) gap vs insertion cosine
ax = axes[0, 1]
lines_b = scatter_panel(
    ax, "cos_insertion_p0.5", "gap5",
    "insertion centered cosine, $p=0.5$",
    "asymmetry: acc(del) $-$ acc(ins), $p=0.5$",
    "(b) asymmetry vs. insertion direction loss",
)
ax.axhline(0, color="0.6", linewidth=0.8, linestyle=":")
sub = m[~m["masked"]]
z = np.polyfit(sub["cos_insertion_p0.5"], sub["gap5"], 1)
xf = np.linspace(sub["cos_insertion_p0.5"].min(), sub["cos_insertion_p0.5"].max(), 50)
ax.plot(xf, np.polyval(z, xf), color="#c2504b", linewidth=1.2)
ax.text(
    0.03, 0.97, "\n".join(lines_b), transform=ax.transAxes, va="top", ha="left", fontsize=8,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.8"),
)

# (c) gap vs deletion cosine
ax = axes[1, 0]
lines_c = scatter_panel(
    ax, "cos_deletion_p0.5", "gap5",
    "deletion centered cosine, $p=0.5$",
    "asymmetry: acc(del) $-$ acc(ins), $p=0.5$",
    "(c) asymmetry vs. deletion direction loss: none",
)
ax.axhline(0, color="0.6", linewidth=0.8, linestyle=":")
ax.text(
    0.03, 0.97, "\n".join(lines_c), transform=ax.transAxes, va="top", ha="left", fontsize=8,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.8"),
)

# (d) gap vs depth per family
ax = axes[1, 1]
for prefix, label, color in FAMILIES:
    g = m[m["family"] == label].sort_values("depth")
    if g.empty:
        continue
    ax.plot(
        g["depth"], g["gap3"],
        linestyle="--" if label.endswith("masked") else "-",
        color=color, marker=DEPTH_MARKERS[2] if len(g) == 1 else "o",
        markersize=5, linewidth=1.4, label=label,
    )
ax.axhline(0, color="0.6", linewidth=0.8, linestyle=":")
ax.set_xticks([2, 3, 4])
ax.set_xlim(1.8, 4.2)
ax.set_xlabel("depth")
ax.set_ylabel("asymmetry: acc(del) $-$ acc(ins), $p=0.3$")
ax.set_title("(d) the variable that moves the gap: depth", fontsize=10)

fig.suptitle(
    "What sets the size of the insertion–deletion asymmetry? "
    f"({len(m)} experiment$\\times$depth pairs with slack census + five-op battery)",
    y=0.995, fontsize=11,
)
handles, labels = axes[0, 0].get_legend_handles_labels()
fam_handles = [
    Line2D([], [], marker="o", linestyle="-" if not l.endswith("masked") else "--",
           color=c, markerfacecolor=c, markersize=6, label=l)
    for (_, l, c) in FAMILIES
]
fig.legend(handles=fam_handles, loc="lower center", ncol=5, fontsize=8, frameon=False,
           bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 0.96))
out = f"{IMG}/sum_slack_gap_correlation.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)

# console summary used for the report text
print("n =", len(m))
for ycol, yname in [("gap5", "gap@0.5"), ("gap3", "gap@0.3")]:
    for xcol, xname in [
        ("slack_median", "slack"),
        ("marginal_frac", "marginal_frac"),
        ("cos_insertion_p0.5", "cos_ins"),
        ("cos_deletion_p0.5", "cos_del"),
        ("depth", "depth"),
        ("clean_acc", "clean"),
    ]:
        if xcol not in m or not m[ycol].notna().any():
            continue
        for name, sub in [("all", m), ("non-imbal", m[~m["masked"]])]:
            s = sub.dropna(subset=[xcol, ycol])
            if len(s) < 3:
                continue
            pr, pp = stats.pearsonr(s[xcol], s[ycol])
            sr, sp = stats.spearmanr(s[xcol], s[ycol])
            print(f"{yname:8s} ~ {xname:13s} [{name:9s}] r={pr:+.2f} (p={pp:.3g})  rho={sr:+.2f} (p={sp:.3g})  n={len(s)}")
print("figure written:", out)
