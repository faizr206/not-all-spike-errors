"""Figures for the split-contrast A0 landscape poster (poster/poster_c.tex).

Each figure is drawn at its printed size on the poster, so LaTeX includes it at
100% and every label keeps its stated point size. The style is deliberately
sparse: no legends (curves are labelled at their ends), no grid, one colour per
operation, and the key numbers written on the plot.

Output: report/image/poster_c/*.pdf

  c_raster_del / c_raster_ins   toy raster strip: deleted vs. inserted spikes
  c_dose_del / c_dose_ins       SHD LIF MLP accuracy vs. budget, shared axes
  c_geometry                    linear readout sees direction, not gain
  c_law                         1,110 conditions vs. centered cosine + probit law
  c_depth                       accuracy/clean at p = 0.5 vs. depth (3 families x 3 seeds)
  c_scope                       deletion vs. uniform insertion, 13 feedforward families
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_poster_figures import (C_STAR, HOLDS, IMG, RES, W, X0,  # noqa: E402
                                 load_rel_at, read_csv, toy_edit)

OUT = IMG / "poster_c"
MM = 1 / 25.4

DEL = "#185FA5"
PROP = "#BA7517"
INS = "#A32D2D"
SWAP = "#444441"
INK = "#1A1A1A"
MUTED = "#6B6A65"
FAINT = "#B4B2A9"

FS = 28  # base label size (pt) at print size
SMALL = 24


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "font.size": FS,
        "axes.labelsize": SMALL,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 1.6,
        "xtick.major.width": 1.6,
        "ytick.major.width": 1.6,
        "xtick.major.size": 8,
        "ytick.major.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.facecolor": "none",
        "figure.facecolor": "none",
        "savefig.transparent": True,
        "pdf.fonttype": 42,
    })


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")  # fixed canvas: no bbox cropping, so size = print size
    plt.close(fig)
    print(f"  poster_c/{name}.pdf")


# ---------------------------------------------------------------------------
def raster(name: str, op: str, edit_color: str, width_mm: float, height_mm: float) -> None:
    rng = np.random.default_rng(7)
    n_neu, T = 8, 60
    rates = np.array([0.5, 0.42, 0.35, 0.27, 0.2, 0.13, 0.08, 0.05])
    S = rng.random((n_neu, T)) < rates[:, None]
    kept, deleted, inserted = toy_edit(S, op, 0.3, np.random.default_rng(21))
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    row_h = height_mm * MM * 72 / n_neu
    ms, mew = row_h * 0.85, (width_mm * MM * 72 / T) * 0.62
    for mask, col in ((kept, INK), (deleted, "#9CC3EA"), (inserted, edit_color)):
        y, x = np.nonzero(mask)
        ax.plot(x, y, "|", color=col, ms=ms, mew=mew)
    ax.set_xlim(-0.8, T - 0.2)
    ax.set_ylim(n_neu - 0.5, -0.5)
    save(fig, name)


def dose(name: str, ops: list[tuple], width_mm: float, height_mm: float) -> None:
    folder = RES / "shd_matched_lif_mlp" / "asymmetry_analysis"
    rows = [r for r in read_csv(folder / "asymmetry_summary.csv") if r["scope"] == "all"]
    clean = 0.6992049469964664
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0.13, 0.17, 0.62, 0.78])
    ax.axhline(100 * clean, color=FAINT, lw=1.6, ls=(0, (4, 3)))
    ax.axhline(5, color=FAINT, lw=1.6, ls=(0, (1, 3)))
    ax.text(0.003, 100 * clean + 1.8, "clean 69.9%", fontsize=SMALL - 2, color=MUTED, va="bottom")
    ax.text(0.003, 6.5, "chance", fontsize=SMALL - 2, color=MUTED, va="bottom")
    for op, label, color, ls, dy in ops:
        sub = sorted((r for r in rows if r["op"] == op), key=lambda r: float(r["level"]))
        lv = np.array([0.0] + [float(r["level"]) for r in sub])
        acc = 100 * np.array([clean] + [float(r["accuracy_mean"]) for r in sub])
        ax.plot(lv, acc, color=color, lw=6, ls=ls, solid_capstyle="round")
        ax.plot(lv[-1], acc[-1], "o", color=color, ms=14)
        ax.annotate(f"{label}\n{acc[-1]:.1f}%", (lv[-1], acc[-1]), xytext=(18, dy),
                    textcoords="offset points", va="center", ha="left", color=color,
                    fontsize=FS, fontweight="bold", annotation_clip=False, linespacing=1.0)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 78)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xticklabels(["0", ".1", ".2", ".3", ".4", ".5"])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("fraction of spikes edited, $p$")
    ax.set_ylabel("test accuracy (%)")
    save(fig, name)


def geometry(width_mm: float, height_mm: float) -> None:
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.55, 1.75)
    ax.set_ylim(-0.12, 1.12)
    ang_b = np.deg2rad(58)
    b = np.array([np.cos(ang_b), np.sin(ang_b)])
    ax.add_patch(Polygon([[0, 0], 1.4 * b, [-0.55, 1.4 * b[1]], [-0.55, 0]], color="#FCEBEB",
                         lw=0, zorder=0))
    ax.plot([-0.06 * b[0], 1.3 * b[0]], [-0.06 * b[1], 1.3 * b[1]], color=MUTED, lw=2,
            ls=(0, (5, 4)))
    ax.text(1.32 * b[0] - 0.02, 1.07, "decision boundary", color=MUTED, fontsize=SMALL,
            ha="left", va="top")
    ax.text(-0.5, 0.95, "wrong class", color=INS, fontsize=FS, va="top")

    def arrow(v, color, lw, label, xy, ha="left"):
        ax.add_patch(FancyArrowPatch((0, 0), v, arrowstyle="-|>", mutation_scale=48, color=color,
                                     lw=lw, shrinkA=0, shrinkB=0, zorder=3))
        ax.text(*xy, label, color=color, fontsize=FS, fontweight="bold", ha=ha, va="center")

    th = np.deg2rad(24)
    s = np.array([np.cos(th), np.sin(th)])
    arrow(1.32 * s, INK, 5, "clean", (1.32 * s[0] + 0.04, 1.32 * s[1]))
    arrow(0.72 * s, DEL, 9, "deletion", (0.74 * s[0] + 0.02, 0.72 * s[1] - 0.13))
    th_i = np.deg2rad(72)
    v_i = 1.0 * np.array([np.cos(th_i), np.sin(th_i)])
    arrow(v_i, INS, 9, "insertion", (v_i[0] + 0.05, v_i[1] - 0.02))
    arc = np.linspace(th, th_i, 50)
    ax.plot(0.4 * np.cos(arc), 0.4 * np.sin(arc), color=MUTED, lw=2)
    mid = (th + th_i) / 2
    ax.text(0.47 * np.cos(mid), 0.47 * np.sin(mid), r"$\theta$", fontsize=FS + 4, color=INK,
            ha="center", va="center")
    ax.text(1.75, -0.1, r"$c = \cos\theta$" + "\nlength cancels in a linear readout",
            fontsize=SMALL, color=MUTED, ha="right", va="bottom")
    save(fig, "c_geometry")


def law(width_mm: float, height_mm: float) -> None:
    rows = read_csv(RES / "cosine_accuracy_law" / "condition_predictions.csv")
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0.12, 0.18, 0.84, 0.78])
    style = {"deletion": (DEL, 0.55, 3), "insertion": (INS, 0.55, 3)}
    for op in ("del_countmatched", "ins_proportional", "swap_uniform", "deletion", "insertion"):
        color, alpha, z = style.get(op, (FAINT, 0.45, 1))
        sel = [r for r in rows if r["op"] == op]
        ax.scatter([float(r["cosine"]) for r in sel], [float(r["rel"]) for r in sel], s=55,
                   color=color, alpha=alpha, edgecolor="none", zorder=z)
    cs = np.linspace(0.0, 0.999, 400)
    ax.plot(cs, norm.cdf((cs / np.sqrt(1 - cs**2) - X0) / W), color=INK, lw=6, zorder=4)
    ax.axvline(C_STAR, color=MUTED, lw=2, ls=(0, (5, 4)), zorder=2)
    ax.text(C_STAR - 0.02, 1.08, f"collapse at $c$ = {C_STAR:.2f}", ha="right", va="top",
            fontsize=SMALL, color=MUTED)
    ax.text(0.02, 0.98, "1,110 runs, 74 models\none curve, $r$ = 0.89", ha="left", va="top",
            fontsize=SMALL, color=INK)
    ax.text(0.97, 0.18, "deletion", color=DEL, fontsize=SMALL, fontweight="bold", ha="right")
    ax.text(0.97, 0.06, "insertion", color=INS, fontsize=SMALL, fontweight="bold", ha="right")
    ax.text(0.97, -0.06, "other edits", color=FAINT, fontsize=SMALL, fontweight="bold",
            ha="right")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.12, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["chance", ".5", "clean"])
    ax.set_xlabel("direction kept: centered cosine $c$")
    ax.set_ylabel("relative accuracy")
    save(fig, "c_law")


def depth(width_mm: float, height_mm: float) -> None:
    rows = read_csv(RES / "hardening_summary" / "depth_seeds_agg.csv")
    fams = ("shd", "har", "hydraulic_leak")
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0.2, 0.24, 0.5, 0.7])
    for op, label, color in (("deletion", "deletion", DEL),
                             ("ins_proportional", "rate-prop.\ninsertion", PROP)):
        vals = []
        for d in (2, 3, 4):
            sub = [r for r in rows if int(r["depth"]) == d and r["family"] in fams]
            vals.append(100 * np.mean([float(r[f"{op}_acc_mean"]) / float(r["clean_mean"])
                                       for r in sub]))
        ax.plot([2, 3, 4], vals, color=color, lw=6, marker="o", ms=14)
        ax.annotate(f"{label} {vals[-1]:.0f}%", (4, vals[-1]), xytext=(16, 0),
                    textcoords="offset points", va="center", color=color, fontsize=SMALL,
                    fontweight="bold", annotation_clip=False, linespacing=1.0)
    ax.set_xticks([2, 3, 4])
    ax.set_xlim(1.8, 4.2)
    ax.set_ylim(50, 102)
    ax.set_yticks([60, 80, 100])
    ax.set_xlabel("hidden layers")
    ax.set_ylabel("% of clean")
    save(fig, "c_depth")


SHORT = {
    "SHD": "SHD", "SSC": "SSC", "SHD (BRF)": "SHD·B", "SSC (BRF)": "SSC·B", "UCI HAR": "HAR",
    "Gas drift": "Gas", "DVS Gesture (MLP)": "DVS", "Hydr. cooler": "Cool",
    "Hydr. leakage": "Leak", "Hydr. stable": "Stab", "Hydr. accum.": "Acc",
    "Hydr. valve$^\\dagger$": "Valve", "MIT-BIH$^\\dagger$": "ECG",
}


def scope(width_mm: float, height_mm: float) -> None:
    rel = load_rel_at(0.5)
    data = []
    for label, exp, chance in HOLDS:
        d, i = rel(exp, "deletion", chance), rel(exp, "insertion", chance)
        data.append((SHORT[label], d, i))
    data.sort(key=lambda t: t[1] - t[2])
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0.11, 0.3, 0.87, 0.52])
    xs = np.arange(len(data))
    for x, (_, d, i) in zip(xs, data):
        ax.plot([x, x], [i, d], color="#D3D1C7", lw=7, solid_capstyle="round", zorder=1)
    ax.scatter(xs, [d for _, d, _ in data], s=220, color=DEL, zorder=3)
    ax.scatter(xs, [i for _, _, i in data], s=220, color=INS, marker="s", zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([n for n, _, _ in data], rotation=45, ha="right", rotation_mode="anchor",
                       fontsize=SMALL - 2)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(-0.08, 1.1)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["chance", "clean"])
    ax.set_xlim(-0.6, len(data) - 0.4)
    ax.text(-0.4, 1.3, "deletion", color=DEL, fontsize=SMALL, fontweight="bold", va="bottom")
    ax.text(2.4, 1.3, "uniform insertion  (at $p$ = 0.5)", color=INS, fontsize=SMALL,
            fontweight="bold", va="bottom")
    save(fig, "c_scope")


def main() -> None:
    setup()
    side_w = 300
    raster("c_raster_del", "deletion", DEL, side_w, 52)
    raster("c_raster_ins", "insertion", INS, side_w, 52)
    dose("c_dose_del", [("deletion", "deletion", DEL, "-", 34),
                        ("ins_proportional", "rate-prop.\ninsertion", PROP, "-", -48)],
         side_w, 200)
    dose("c_dose_ins", [("insertion", "uniform\ninsertion", INS, "-", 30),
                        ("swap_uniform", "swap", SWAP, (0, (3, 1.5)), -20)], side_w, 200)
    geometry(380, 150)
    law(380, 185)
    depth(290, 115)
    scope(400, 120)


if __name__ == "__main__":
    main()
