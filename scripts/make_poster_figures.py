"""Vector (PDF) figures for the A0 poster and the paper.

Every figure is drawn twice, once per target, with sizes and fonts chosen so it
can be included at 100% scale:

  poster  report/.../image/poster/<name>.pdf   ~8.7 in wide (one A0 column), 20-26 pt text
  paper   report/.../image/paper/<name>.pdf    ~6.5 in wide (article \\textwidth), 9-10 pt text

Figures
  fig_edit_schematic   toy raster: the five matched-budget edits at p = 0.3 (new)
  fig_geometry         why direction matters: rate profiles + readout geometry (new)
  fig_ops_dose         SHD LIF MLP, five operations vs. budget
  fig_cosine_law       1,170 conditions vs. centered cosine with the fitted probit
  fig_depth            accuracy/clean at p = 0.5 vs. depth, three seeds
  fig_all_datasets     relative accuracy at p = 0.5 for every family, holds vs. breaks
  fig_recurrent        recurrent LIF vs. BRF at p = 0.5

Usage
  python scripts/make_poster_figures.py            # both targets
  python scripts/make_poster_figures.py poster     # one target
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
IMG = ROOT / "report" / "image"

X0, W = 1.1130, 0.8433  # global fit, results/cosine_accuracy_law/fit_parameters.csv
C_STAR = 0.7439

OP_ORDER = ["deletion", "ins_proportional", "insertion", "del_countmatched", "swap_uniform"]
OP_COLOR = {  # same palette as the split-contrast poster (make_poster_c_figures.py)
    "deletion": "#185FA5",
    "ins_proportional": "#BA7517",
    "insertion": "#A32D2D",
    "del_countmatched": "#7F77DD",
    "swap_uniform": "#444441",
}
OP_MARKER = {"deletion": "o", "ins_proportional": "^", "insertion": "s",
             "del_countmatched": "D", "swap_uniform": "X"}
OP_LABEL = {
    "deletion": "Deletion (uniform)",
    "ins_proportional": "Insertion (rate-prop.)",
    "insertion": "Insertion (uniform)",
    "del_countmatched": "Deletion (count-matched)",
    "swap_uniform": "Swap (count-preserving)",
}
OP_SHORT = {
    "deletion": "Deletion",
    "ins_proportional": "Insertion\n(rate-prop.)",
    "insertion": "Insertion\n(uniform)",
    "del_countmatched": "Deletion\n(count-m.)",
    "swap_uniform": "Swap",
}

TARGETS = {
    # width: one column; fs: base font size; lw/ms: line width / marker size
    "poster": dict(width=8.7, fs=28, lw=4.0, ms=13, tick=25, legend=24, small=23),
    "paper": dict(width=6.5, fs=9.5, lw=1.6, ms=5.5, tick=8.5, legend=8, small=7.5),
}


def setup(t: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": t["fs"],
        "axes.titlesize": t["fs"],
        "axes.labelsize": t["fs"],
        "xtick.labelsize": t["tick"],
        "ytick.labelsize": t["tick"],
        "legend.fontsize": t["legend"],
        "axes.linewidth": t["lw"] * 0.35,
        "xtick.major.width": t["lw"] * 0.35,
        "ytick.major.width": t["lw"] * 0.35,
        "xtick.major.size": t["fs"] * 0.3,
        "ytick.major.size": t["fs"] * 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.alpha": 0.25,
        "grid.linewidth": t["lw"] * 0.2,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,  # embed TrueType, not Type 3
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def save(fig, target: str, name: str) -> None:
    out = IMG / target
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", transparent=(target == "poster"))
    plt.close(fig)
    print(f"  {target}/{name}.pdf")


# ---------------------------------------------------------------------------
# Toy edit operators (same definitions as the experiments, on a small raster)
# ---------------------------------------------------------------------------
def toy_edit(S: np.ndarray, op: str, p: float, rng: np.random.Generator):
    """Return (kept, deleted, inserted) boolean masks for a binary raster S."""
    N = int(S.sum())
    K = int(round(p * N))
    on = np.argwhere(S)
    off = np.argwhere(~S)
    deleted = np.zeros_like(S)
    inserted = np.zeros_like(S)
    if op in ("deletion", "swap_uniform"):
        idx = rng.choice(len(on), K, replace=False)
        deleted[tuple(on[idx].T)] = True
    if op in ("insertion", "swap_uniform"):
        idx = rng.choice(len(off), K, replace=False)
        inserted[tuple(off[idx].T)] = True
    if op == "ins_proportional":
        counts = S.sum(1).astype(float)
        alloc = rng.multinomial(K, counts / counts.sum())
        for n, k in enumerate(alloc):
            empty = np.flatnonzero(~S[n])
            k = min(k, len(empty))
            inserted[n, rng.choice(empty, k, replace=False)] = True
    if op == "del_countmatched":
        per = K // S.shape[0]
        extra = K - per * S.shape[0]
        order = rng.permutation(S.shape[0])
        for j, n in enumerate(order):
            k = per + (1 if j < extra else 0)
            full = np.flatnonzero(S[n])
            k = min(k, len(full))
            deleted[n, rng.choice(full, k, replace=False)] = True
    kept = S & ~deleted
    return kept, deleted, inserted


def fig_edit_schematic(target: str, t: dict) -> None:
    rng = np.random.default_rng(3)
    n_neu, T = 10, 28
    rates = np.array([0.55, 0.45, 0.38, 0.30, 0.22, 0.15, 0.10, 0.07, 0.04, 0.03])
    S = rng.random((n_neu, T)) < rates[:, None]
    p = 0.3
    panels = [("clean", "Clean")] + [(op, OP_LABEL[op]) for op in OP_ORDER]

    fig = plt.figure(figsize=(t["width"], t["width"] * (0.78 if target == "paper" else 0.95)))
    gs = fig.add_gridspec(2, 3, hspace=0.42 if target == "paper" else 0.75, wspace=0.12)
    # raster ticks: height ~75% of a neuron row, width ~60% of a time bin
    fig_h = t["width"] * (0.78 if target == "paper" else 0.95)
    ms = 72 * (fig_h * 0.36 / n_neu) * 0.8
    mew = 72 * (t["width"] / 3 * 0.78 / (T + 1)) * 0.6
    for i, (op, title) in enumerate(panels):
        sub = gs[i // 3, i % 3].subgridspec(1, 2, width_ratios=[4.2, 1], wspace=0.06)
        ax = fig.add_subplot(sub[0])
        axb = fig.add_subplot(sub[1], sharey=ax)
        if op == "clean":
            kept, deleted, inserted = S, np.zeros_like(S), np.zeros_like(S)
        else:
            kept, deleted, inserted = toy_edit(S, op, p, np.random.default_rng(11 + i))
        col = "black" if op == "clean" else OP_COLOR[op]
        y, x = np.nonzero(kept)
        ax.plot(x, y, "|", color="0.1", ms=ms, mew=mew)
        y, x = np.nonzero(deleted)
        ax.plot(x, y, "|", color="0.78", ms=ms, mew=mew)
        y, x = np.nonzero(inserted)
        ax.plot(x, y, "|", color=OP_COLOR["insertion"] if op != "ins_proportional"
                else OP_COLOR["ins_proportional"], ms=ms, mew=mew)
        ax.set_xlim(-1, T)
        ax.set_ylim(n_neu - 0.4, -0.6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title.replace("count-matched", "count-m.").replace("count-preserving", "preserving").replace(" (", "\n(") if target == "poster" else title.replace(" (", "\n("), fontsize=t["small"], color=col,
                     fontweight="bold", loc="left", pad=t["fs"] * 0.25)
        # per-neuron rate bars: clean outline vs edited fill
        clean_c = S.sum(1)
        new_c = (kept | inserted).sum(1)
        yy = np.arange(n_neu)
        axb.barh(yy, new_c, color=col if op != "clean" else "0.3", height=0.7, alpha=0.85)
        axb.barh(yy, clean_c, fill=False, edgecolor="0.2", height=0.7, lw=t["lw"] * 0.25)
        axb.set_xlim(0, T * 0.75)
        axb.axis("off")
        if i == 0:
            ax.set_ylabel("neuron", fontsize=t["small"])
            ax.text(-0.6, n_neu + 0.35, "time $\\rightarrow$", fontsize=t["small"] * 0.9,
                    va="top")
            axb.text(0, n_neu + 0.35, "rate", fontsize=t["small"] * 0.9, va="top")
    # legend row
    def tick(c, lab):
        return plt.Line2D([], [], ls="", marker="|", color=c, ms=ms, mew=mew * 1.5, label=lab)
    h = [tick("0.1", "kept spike"), tick("0.78", "deleted"),
         tick(OP_COLOR["insertion"], "inserted (uniform)"),
         tick(OP_COLOR["ins_proportional"], "inserted (rate-prop.)")]
    fig.legend(handles=h, loc="lower center", ncol=2 if target == "poster" else 4,
               bbox_to_anchor=(0.5, -0.1 if target == "poster" else -0.04),
               fontsize=t["small"], handletextpad=0.2, columnspacing=1.0)
    save(fig, target, "fig_edit_schematic")


# ---------------------------------------------------------------------------
def centered_cos(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


GEOM_RUN = RES / "shd_matched_lif_mlp" / "asymmetry_analysis"  # the SHD worked example


def shd_geometry_data(p: float = 0.5):
    """Real numbers behind fig_geometry: test-set mean rate of every last-hidden-layer neuron
    (clean and edited, all layers edited at budget p), the per-sample centered cosine of each
    operation, and the SHD collapse cosine of the law."""
    d = np.load(GEOM_RUN / "arrays.npz")
    clean = d["clean_profile"].astype(float)
    prof = {op: d[f"profile__{op}__all__{p}"] for op in ("deletion", "ins_proportional", "insertion")}
    cos = {}
    with open(GEOM_RUN / "asymmetry_summary.csv") as f:
        for r in csv.DictReader(f):
            if r["scope"] == "all" and abs(float(r["level"]) - p) < 1e-9:
                cos[r["op"]] = float(r["cosine_centered_mean"])
    with open(RES / "cosine_accuracy_law" / "fit_parameters.csv") as f:
        c_star = next(float(r["collapse_cosine"]) for r in csv.DictReader(f)
                      if r["scope"] == "group:dataset=shd")
    return clean, prof, cos, c_star


def fig_geometry(target: str, t: dict) -> None:
    clean, prof, cos, c_star = shd_geometry_data()
    gain = {op: float(clean @ prof[op] / (clean @ clean)) for op in ("deletion", "ins_proportional")}
    label = {"deletion": f"Deletion: $\\times{gain['deletion']:.2f}$",
             "ins_proportional": f"Insertion (rate-prop.): $\\times{gain['ins_proportional']:.1f}$",
             "insertion": "Insertion (uniform): floor + noise"}
    poster = target == "poster"
    if poster:  # shorter labels at poster font sizes
        label = {"deletion": f"Deletion $\\times{gain['deletion']:.2f}$",
                 "ins_proportional": f"Rate-prop. $\\times{gain['ins_proportional']:.1f}$",
                 "insertion": "Uniform: floor + noise"}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(t["width"], t["width"] * 0.5),
                                 gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.25))
    order = np.argsort(clean)[::-1]
    xs = np.arange(len(clean))
    a1.fill_between(xs, clean[order], step="mid", color="0.82", label="clean", lw=0)
    for op in ("insertion", "ins_proportional", "deletion"):
        a1.step(xs, prof[op][order], where="mid", color=OP_COLOR[op], lw=t["lw"] * 0.3,
                label=label[op])
    a1.set_xlabel("neuron (sorted by clean rate)")
    a1.set_ylabel("firing rate" if poster else "mean firing rate (spikes/step)")
    a1.set_xlim(0, len(clean) - 1)
    a1.set_xticks([0, len(clean) - 1], ["1", str(len(clean))])
    a1.set_ylim(0, 1.3 if poster else 1.0)
    a1.set_yticks([0, 0.2, 0.4, 0.6])
    a1.set_title("(a) SHD per-neuron rates" if poster else "(a) per-neuron rates, SHD model",
                 loc="left", fontsize=t["fs"] * 0.9)
    handles, labels = a1.get_legend_handles_labels()
    keep = [0, 3, 2, 1]  # clean, deletion, rate-prop., uniform
    leg = a1.legend([handles[i] for i in keep], [labels[i] for i in keep], loc="upper right",
                    fontsize=t["small"], handlelength=1.0, borderaxespad=0.1, labelspacing=0.3)
    for line in leg.get_lines():
        line.set_linewidth(t["lw"] * 0.8)

    # (b) readout geometry in centered-rate space; angles are the measured per-sample cosines
    a2.set_aspect("equal")
    a2.grid(False)
    for sp in a2.spines.values():
        sp.set_visible(False)
    a2.set_xticks([])
    a2.set_yticks([])
    L = 1.25
    a2.set_xlim(-0.35, L)
    a2.set_ylim(-0.45, L)
    th = np.deg2rad(5)  # direction of the clean code
    ang = {op: th + np.arccos(cos[op]) for op in ("deletion", "insertion")}
    ang_b = th + np.arccos(c_star)  # boundary at the SHD collapse angle
    bx, by = np.cos(ang_b), np.sin(ang_b)
    a2.fill([0, 1.6 * bx, -0.4, -0.4, 0], [0, 1.6 * by, 1.6 * by, -0.4, -0.4],
            color=OP_COLOR["insertion"], alpha=0.07, lw=0)
    a2.plot([-0.25 * bx, 1.6 * bx], [-0.25 * by, 1.6 * by], color="0.4", lw=t["lw"] * 0.4,
            ls="--")
    a2.text(1.2 * bx + 0.1, 1.2 * by, "decision\nboundary", fontsize=t["small"] * 0.85,
            color="0.35", ha="left", va="top")
    a2.text(-0.32, 0.45, "other\nclass", fontsize=t["small"] * 0.85,
            color=OP_COLOR["insertion"], alpha=0.85)

    def arrow(v, color, lw, label=None, off=(0, 0), ha="left"):
        a2.add_patch(FancyArrowPatch((0, 0), v, arrowstyle="-|>", mutation_scale=t["fs"] * 1.1,
                                     color=color, lw=lw, shrinkA=0, shrinkB=0))
        if label:
            a2.text(v[0] + off[0], v[1] + off[1], label, color=color, fontsize=t["small"],
                    ha=ha, va="center", fontweight="bold")

    def unit(a):
        return np.array([np.cos(a), np.sin(a)])

    arrow(1.08 * unit(th), "0.15", t["lw"] * 0.7, "clean", (0.03, -0.03))
    arrow(0.62 * unit(ang["deletion"]), OP_COLOR["deletion"], t["lw"] * 0.9,
          f"deletion\n$c = {cos['deletion']:.2f}$", (0.05, -0.02))
    arrow(0.98 * unit(ang["insertion"]), OP_COLOR["insertion"], t["lw"] * 0.9,
          f"insertion\n$c = {cos['insertion']:.2f}$", (-0.03, 0.13), ha="center")
    for op, r in (("deletion", 0.24), ("insertion", 0.36)):
        arc = np.linspace(th, ang[op], 40)
        a2.plot(r * np.cos(arc), r * np.sin(arc), color=OP_COLOR[op], lw=t["lw"] * 0.35)
    a2.text(0.5, -0.44, r"$c=\cos\theta$;  gain $\|r\|$ cancels",
            fontsize=t["small"], ha="center", va="bottom", color="0.25")
    a2.set_title("(b) linear readout sees direction", loc="left", fontsize=t["fs"] * 0.9)
    save(fig, target, "fig_geometry")


# ---------------------------------------------------------------------------
def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def end_labels(ax, ends: list[tuple[float, str, str]], x: float, min_gap: float, fs: float) -> None:
    """Label curve ends at x, nudging labels apart so they never overlap."""
    ends = sorted(ends)
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for (y0, text, color), y in zip(ends, ys):
        ax.annotate(text, (x, y0), xytext=(x + 0.012, y), textcoords="data", va="center",
                    ha="left", color=color, fontsize=fs, fontweight="bold",
                    annotation_clip=False)


def fig_ops_dose(target: str, t: dict) -> None:
    """(a) accuracy and (b) centered cosine vs. budget for the five operations."""
    folder = RES / "shd_matched_lif_mlp" / "asymmetry_analysis"
    rows = [r for r in read_csv(folder / "asymmetry_summary.csv") if r["scope"] == "all"]
    clean = 0.6992049469964664  # asymmetry_meta.json
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(t["width"], t["width"] * 0.4),
                                 gridspec_kw=dict(wspace=0.75))
    short = {"deletion": "deletion", "ins_proportional": "rate-prop. ins.",
             "insertion": "uniform ins.", "del_countmatched": "count-m. del.",
             "swap_uniform": "swap"}
    ends_a, ends_c = [], []
    for op in OP_ORDER:
        sub = sorted((r for r in rows if r["op"] == op), key=lambda r: float(r["level"]))
        lv = [0.0] + [float(r["level"]) for r in sub]
        acc = 100 * np.array([clean] + [float(r["accuracy_mean"]) for r in sub])
        cos = np.array([1.0] + [float(r["cosine_centered_mean"]) for r in sub])
        ls = (0, (4, 2)) if op in ("del_countmatched", "swap_uniform") else "-"
        for ax, y in ((a1, acc), (a2, cos)):
            ax.plot(lv, y, color=OP_COLOR[op], lw=t["lw"], ls=ls, solid_capstyle="round")
            ax.plot(lv[-1], y[-1], "o", color=OP_COLOR[op], ms=t["ms"] * 0.8)
        ends_a.append((acc[-1], f"{short[op]} {acc[-1]:.0f}%", OP_COLOR[op]))
        ends_c.append((cos[-1], f"{short[op]} {cos[-1]:.2f}", OP_COLOR[op]))
    a1.axhline(5, color="0.6", ls=(0, (1, 2)), lw=t["lw"] * 0.4)
    a1.text(0.01, 6.5, "chance", fontsize=t["small"], color="0.45", va="bottom")
    end_labels(a1, ends_a, 0.5, 6.0, t["small"])
    end_labels(a2, ends_c, 0.5, 0.055, t["small"])
    a1.set_ylim(0, 75)
    a1.set_ylabel("test accuracy (%)")
    a1.set_title("(a) accuracy", loc="left", fontsize=t["fs"])
    a2.set_ylim(0.38, 1.02)
    a2.set_ylabel("centered cosine $c$")
    a2.set_title("(b) direction kept", loc="left", fontsize=t["fs"])
    for ax in (a1, a2):
        ax.set_xlim(0, 0.5)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_xlabel("edit budget $p$")
    save(fig, target, "fig_ops_dose")


def fig_cosine_law(target: str, t: dict) -> None:
    rows = read_csv(RES / "cosine_accuracy_law" / "condition_predictions.csv")
    fig, ax = plt.subplots(figsize=(t["width"], t["width"] * 0.6))
    for op in OP_ORDER:
        sel = [r for r in rows if r["op"] == op]
        c = np.array([float(r["cosine"]) for r in sel])
        rel = np.array([float(r["rel"]) for r in sel])
        ax.scatter(c, rel, s=(t["ms"] * 0.55) ** 2, marker=OP_MARKER[op], color=OP_COLOR[op],
                   alpha=0.45, edgecolor="none", label=OP_LABEL[op], rasterized=False)
    cs = np.linspace(0.0, 0.999, 400)
    ax.plot(cs, norm.cdf((cs / np.sqrt(1 - cs**2) - X0) / W), color="black", lw=t["lw"] * 1.1,
            label="law: $\\Phi((x-x_0)/w)$")
    ax.axvline(C_STAR, color="0.3", ls="--", lw=t["lw"] * 0.4)
    ax.text(C_STAR - 0.015, -0.12, f"collapse\n$c^*$={C_STAR:.2f}", ha="right", va="bottom",
            fontsize=t["small"], color="0.25")
    ax.text(0.03, 0.97, "1,170 conditions, 78 models\n$r=0.90$, RMSE 0.16",
            transform=ax.transAxes, va="top", fontsize=t["small"])
    ax.set_xlabel(r"centered cosine $c$ (edited vs. clean last-layer rates)")
    ax.set_ylabel("relative accuracy")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.15, 1.12)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
                    fontsize=t["small"], markerscale=1.4, handletextpad=0.2,
                    columnspacing=0.8)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    save(fig, target, "fig_cosine_law")


def fig_depth(target: str, t: dict) -> None:
    rows = read_csv(RES / "hardening_summary" / "depth_seeds_agg.csv")
    fams = [("shd", "SHD"), ("har", "UCI HAR"), ("hydraulic_leak", "Hydr. leakage")]
    fig, axes = plt.subplots(1, 3, figsize=(t["width"], t["width"] * 0.48), sharey=True)
    for ax, (fam, title) in zip(axes, fams):
        sub = sorted((r for r in rows if r["family"] == fam), key=lambda r: int(r["depth"]))
        d = [int(r["depth"]) for r in sub]
        cl = np.array([float(r["clean_mean"]) for r in sub])
        for op in ("deletion", "ins_proportional", "insertion"):
            m = np.array([float(r[f"{op}_acc_mean"]) for r in sub])
            s = np.array([float(r[f"{op}_acc_std"]) for r in sub])
            ax.errorbar(d, 100 * m / cl, yerr=100 * s / cl, marker=OP_MARKER[op],
                        color=OP_COLOR[op], lw=t["lw"], ms=t["ms"], capsize=t["ms"] * 0.4,
                        elinewidth=t["lw"] * 0.5, label=OP_LABEL[op])
        ax.axhline(100, color="0.5", ls=":", lw=t["lw"] * 0.4)
        ax.set_title(title, fontsize=t["fs"] * 0.9)
        ax.set_xticks([2, 3, 4])
        ax.set_xlim(1.7, 4.3)
        ax.set_xlabel("depth")
    axes[0].set_ylabel("acc. / clean at $p=0.5$ (%)")
    axes[0].set_ylim(0, 108)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3 if target == "paper" else 2,
               bbox_to_anchor=(0.5, -0.36 if target == "poster" else -0.16),
               fontsize=t["small"], handletextpad=0.3, columnspacing=1.0)
    save(fig, target, "fig_depth")


DEPTH_FAMILIES = [  # the eight LIF MLP families without class imbalance, depths 2-4
    ("shd", "SHD"), ("har", "UCI HAR"), ("gasdrift", "Gas drift"),
    ("hydraulic_cooler", "Hydr. cooler"), ("hydraulic_leak", "Hydr. leakage"),
    ("hydraulic_stable", "Hydr. stable"), ("hydraulic_accum", "Hydr. accum."),
    ("dvslip", "DVS-Lip"),
]
DEPTH_OPS = ("deletion", "ins_proportional", "insertion")


def load_depth_families(level: float = 0.5) -> dict:
    """Per family and depth: retention (acc/clean) and centered cosine per op.

    Families with seed replicates (hardening_summary/depth_seeds.csv: SHD, HAR,
    hydraulic leakage) use the mean over seeds 42/43/44; the others use the
    seed-42 run from the cross-dataset sweep.
    """
    sweep = {}
    for r in read_csv(RES / "asymmetry_sweep_summary" / "all_experiments_scope_all.csv"):
        if r["scope"] == "all" and abs(float(r["level"]) - level) < 1e-9:
            sweep[(r["experiment"], r["op"])] = r
    seeds = read_csv(RES / "hardening_summary" / "depth_seeds.csv")
    out = {}
    for fam, _ in DEPTH_FAMILIES:
        for d in (2, 3, 4):
            reps = [r for r in seeds if r["family"] == fam and int(r["depth"]) == d]
            if reps:
                ret = {op: np.mean([float(r[f"{op}_acc"]) / float(r["clean"]) for r in reps])
                       for op in DEPTH_OPS}
                cos = {op: np.mean([float(r[f"{op}_cos"]) for r in reps]) for op in DEPTH_OPS}
            else:
                exp = f"{fam}_matched_lif_mlp" + ("" if d == 2 else f"_w512_d{d}")
                ret = {op: float(sweep[(exp, op)]["accuracy_mean"])
                       / float(sweep[(exp, op)]["clean_accuracy"]) for op in DEPTH_OPS}
                cos = {op: float(sweep[(exp, op)]["cosine_centered_mean"]) for op in DEPTH_OPS}
            out[(fam, d)] = dict(ret=ret, cos=cos, seeds=max(len(reps), 1))
    return out


def fig_depth_all(target: str, t: dict) -> None:
    data = load_depth_families()
    depths = np.array([2, 3, 4])
    shift = {"deletion": -0.07, "ins_proportional": 0.0, "insertion": 0.07}
    fig, axes = plt.subplots(1, 2, figsize=(t["width"], t["width"] * (0.42 if target == "paper" else 0.62)))
    for ax, key, scale in ((axes[0], "ret", 100.0), (axes[1], "cos", 1.0)):
        for op in DEPTH_OPS:
            x = depths + shift[op]
            per_fam = np.array([[scale * data[(fam, d)][key][op] for d in depths]
                                for fam, _ in DEPTH_FAMILIES])
            for row in per_fam:
                ax.plot(x, row, color=OP_COLOR[op], lw=t["lw"] * 0.45, alpha=0.35, zorder=1)
            mean = per_fam.mean(axis=0)
            ax.plot(x, mean, color=OP_COLOR[op], lw=t["lw"], marker=OP_MARKER[op], ms=t["ms"],
                    zorder=3, label=OP_LABEL[op])
            print(f"  depth-all {key} {op}: " + " ".join(f"{m:.3f}" for m in mean))
        ax.set_xticks(depths)
        ax.set_xlim(1.7, 4.3)
        ax.set_xlabel("depth")
    axes[0].axhline(100, color="0.5", ls=":", lw=t["lw"] * 0.4)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("acc. / clean at $p=0.5$ (%)")
    axes[0].set_title("(a) retention", fontsize=t["fs"] * 0.9)
    poster = target == "poster"
    axes[1].axhline(C_STAR, color="0.35", ls="--", lw=t["lw"] * 0.5, zorder=2,
                    label=f"law collapse $c^*={C_STAR:.2f}$")
    axes[1].set_ylim(0.3, 1.0)
    axes[1].set_ylabel("centered cosine $c$ at $p=0.5$")
    axes[1].set_title("(b) direction of the code" if not poster else "(b) cosine", fontsize=t["fs"] * 0.9)
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    h, l = h + h2[-1:], l + l2[-1:]
    poster = target == "poster"
    fig.subplots_adjust(left=0.09 if not poster else 0.13, right=0.98, top=0.9,
                        bottom=0.3 if not poster else 0.5, wspace=0.3 if not poster else 0.55)
    fig.legend(h, l, loc="lower center", ncol=2 if poster else 4, bbox_to_anchor=(0.5, 0.0),
               fontsize=t["small"], handletextpad=0.3, columnspacing=1.0, frameon=False)
    save(fig, target, "fig_depth_all")


# ---------------------------------------------------------------------------
def load_rel_at(level: float = 0.5):
    acc = {}
    clean = {}
    for src in ("asymmetry_sweep_summary", "rot_mnist_asymmetry_sweep_summary"):
        for r in read_csv(RES / src / "all_experiments_scope_all.csv"):
            if r["scope"] != "all":
                continue
            acc[(r["experiment"], float(r["level"]), r["op"])] = float(r["accuracy_mean"])
            clean.setdefault(r["experiment"], float(r["clean_accuracy"]))
    for r in read_csv(RES / "balanced_rescore" / "balanced_vs_overall.csv"):
        if r["weighting"] != "balanced" or r["depth"] != "2":
            continue
        key = ("bal:" + r["experiment"], float(r["level"]), r["op"])
        acc[key] = float(r["balanced_accuracy_mean"])
        clean["bal:" + r["experiment"]] = float(r["clean_balanced_accuracy"])

    def rel(exp, op, chance):
        return (acc[(exp, level, op)] - chance) / (clean[exp] - chance)

    return rel


HOLDS = [
    ("SHD", "shd_matched_lif_mlp", 0.05),
    ("SSC", "ssc_matched_lif_mlp", 1 / 35),
    ("SHD (BRF)", "shd_matched_brf_mlp", 0.05),
    ("SSC (BRF)", "ssc_matched_brf_mlp", 1 / 35),
    ("UCI HAR", "har_matched_lif_mlp", 1 / 6),
    ("Gas drift", "gasdrift_matched_lif_mlp", 1 / 6),
    ("DVS Gesture (MLP)", "dvsgesture_matched_lif_mlp", 1 / 11),
    ("DVS-Lip (MLP)", "dvslip_matched_lif_mlp", 1 / 100),
    ("Hydr. cooler", "hydraulic_cooler_matched_lif_mlp", 1 / 3),
    ("Hydr. leakage", "hydraulic_leak_matched_lif_mlp", 1 / 3),
    ("Hydr. stable", "hydraulic_stable_matched_lif_mlp", 0.5),
    ("Hydr. accum.", "hydraulic_accum_matched_lif_mlp", 0.25),
    ("Hydr. valve$^\\dagger$", "bal:hydraulic_valve_matched_lif_mlp_balanced", 0.25),
    ("MIT-BIH$^\\dagger$", "bal:mitbih_matched_lif_mlp_balanced", 0.25),
]
BREAKS = [
    ("DVS Gesture (CNN)", "dvsgesture_matched_lif", 1 / 11),
    ("DVS-Lip (CNN)", "dvslip_matched_lif", 1 / 100),
    ("CIFAR10-DVS (CNN)", "cifar10dvs_lif", 0.10),
    ("rot-MNIST OddCount", "odd_mnist_matched_lif_mlp", 0.25),
]


def fig_all_datasets(target: str, t: dict) -> None:
    rel = load_rel_at(0.5)
    rows = HOLDS + [None] + BREAKS
    n = len(rows)
    fig, ax = plt.subplots(figsize=(t["width"], t["width"] * (1.05 if target == "poster" else 0.78)))
    ax.grid(axis="y", visible=False)
    for i, row in enumerate(rows):
        y = n - 1 - i
        if row is None:
            ax.axhline(y, color="0.35", lw=t["lw"] * 0.3)
            continue
        label, exp, chance = row
        v = {op: rel(exp, op, chance) for op in ("deletion", "ins_proportional", "insertion")}
        ax.plot([v["deletion"], v["insertion"]], [y, y], color="0.8", lw=t["lw"] * 0.9,
                solid_capstyle="round", zorder=1)
        for op, val in v.items():
            ax.plot(np.clip(val, -0.1, 1.08), y, marker=OP_MARKER[op], color=OP_COLOR[op],
                    ms=t["ms"] * 0.95, ls="", zorder=3, mfc="white" if exp.startswith("bal:")
                    else OP_COLOR[op], mew=t["lw"] * 0.4)
    ys = [n - 1 - i for i, r in enumerate(rows) if r is not None]
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows if r is not None])
    ax.tick_params(axis="y", length=0)
    sep = n - 1 - len(HOLDS)
    ax.text(1.12, (n - 1 + sep) / 2, "asymmetry holds", rotation=-90, ha="left", va="center",
            fontsize=t["small"], color="0.3", transform=ax.get_yaxis_transform())
    ax.text(1.12, (sep - 0) / 2 - 0.5, "breaks", rotation=-90, ha="left", va="center",
            fontsize=t["small"], color="0.3", transform=ax.get_yaxis_transform())
    ax.axvline(0, color="0.5", ls=":", lw=t["lw"] * 0.35)
    ax.axvline(1, color="0.3", ls="--", lw=t["lw"] * 0.35)
    ax.set_xlim(-0.12, 1.1)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["chance", ".25", ".5", ".75", "clean"])
    ax.set_xlabel("relative accuracy at $p=0.5$")
    h = [plt.Line2D([], [], ls="", marker=OP_MARKER[op], color=OP_COLOR[op], ms=t["ms"],
                    label=OP_SHORT[op].replace("\n", " ")) for op in
         ("deletion", "ins_proportional", "insertion")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3,
              fontsize=t["small"], handletextpad=0.1, columnspacing=0.8)
    save(fig, target, "fig_all_datasets")


def fig_recurrent(target: str, t: dict) -> None:
    rows = [r for r in read_csv(RES / "hardening_summary" / "recurrent_ops.csv")
            if abs(float(r["level"]) - 0.5) < 1e-9]
    models = [("shd_matched_lif", "Recurrent LIF"), ("shd_matched_brf", "Recurrent BRF")]
    fig, ax = plt.subplots(figsize=(t["width"], t["width"] * 0.42))
    bw = 0.15
    for j, (m, _) in enumerate(models):
        r = next(x for x in rows if x["model"] == m)
        clean = float(r["clean"])
        for k, op in enumerate(OP_ORDER):
            relv = (float(r[f"{op}_acc"]) - 0.05) / (clean - 0.05)
            ax.bar(j + (k - 2) * bw, relv, bw * 0.92, color=OP_COLOR[op],
                   label=OP_LABEL[op] if j == 0 else None)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{lab}" for _, lab in models])
    ax.set_ylabel("rel. acc. at $p=0.5$")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=t["small"],
              handlelength=1.0)
    save(fig, target, "fig_recurrent")


def fig_mechanism(target: str, t: dict) -> None:
    """Direction, not count: SHD LIF MLP at p = 0.5, edits grouped by whether they keep the
    direction of the rate code. Source: gain_swap_mitigation/swap_and_recentering.csv
    (3 repeats; accuracy_raw, cosine_centered)."""
    rows = read_csv(RES / "shd_matched_lif_mlp" / "gain_swap_mitigation" / "swap_and_recentering.csv")
    clean, chance = 0.6992049469964664, 0.05
    stats = {}
    for op in ("deletion", "ins_proportional", "swap_proportional", "insertion", "swap_uniform"):
        sel = [r for r in rows if r["op"] == op and abs(float(r["level"]) - 0.5) < 1e-9]
        stats[op] = (100 * np.mean([float(r["accuracy_raw"]) for r in sel]),
                     np.mean([float(r["cosine_centered"]) for r in sel]))
    color = dict(OP_COLOR, swap_proportional="#0F6F6B", swap_uniform="#7F77DD")  # move = purple, as in p_* figures
    label = {"deletion": "delete half", "ins_proportional": "add, rate-prop.",
             "swap_proportional": "move, rate-prop.", "insertion": "add, uniform",
             "swap_uniform": "move, uniform"}
    count = {"deletion": "count $-50\\%$", "ins_proportional": "count $+50\\%$",
             "swap_proportional": "count same", "insertion": "count $+50\\%$",
             "swap_uniform": "count same"}
    order = ["deletion", "ins_proportional", "swap_proportional", "insertion", "swap_uniform"]
    y = np.array([0, 1, 2, 3.6, 4.6])
    fig, ax = plt.subplots(figsize=(t["width"], t["width"] * 0.62))
    for yi, op in zip(y, order):
        acc, cos = stats[op]
        ax.barh(yi, acc, 0.72, color=color[op])
        txt = f"{acc:.0f}%   $c$={cos:.2f}"
        if acc > 30:
            ax.text(acc - 1.5, yi, txt, va="center", ha="right", color="white", fontsize=t["small"])
        else:
            ax.text(acc + 1.2, yi, txt, va="center", fontsize=t["small"])
        ax.text(-1.5, yi, f"{label[op]}\n{count[op]}", va="center", ha="right",
                fontsize=t["small"], linespacing=0.95)
    ax.axvline(100 * clean, color="black", lw=t["lw"] * 0.4, ls="--")
    ax.text(100 * clean, -0.75, "clean", ha="center", fontsize=t["small"])
    ax.axvline(100 * chance, color="0.55", lw=t["lw"] * 0.4, ls=(0, (1, 2)))
    ax.text(100 * chance, -0.75, "chance", ha="center", fontsize=t["small"], color="0.45")
    ax.text(76, 1, "direction\nkept", ha="left", va="center", fontsize=t["fs"],
            color="#0F6F6B", fontweight="bold")
    ax.text(76, 4.1, "direction\nrotated", ha="left", va="center", fontsize=t["fs"],
            color=OP_COLOR["insertion"], fontweight="bold")
    ax.axhline(2.8, color="0.75", lw=t["lw"] * 0.3)
    ax.set_ylim(5.4, -0.9)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("test accuracy at $p=0.5$ (%)")
    save(fig, target, "fig_mechanism")


FIGS = [fig_edit_schematic, fig_geometry, fig_ops_dose, fig_cosine_law, fig_depth, fig_depth_all,
        fig_all_datasets, fig_recurrent, fig_mechanism]


def main() -> None:
    targets = sys.argv[1:] or list(TARGETS)
    for target in targets:
        t = TARGETS[target]
        setup(t)
        print(f"[{target}]")
        for f in FIGS:
            f(target, t)


if __name__ == "__main__":
    main()
