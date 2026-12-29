"""Simplified poster figures (one idea each, direct labels, transparent background).

Drawn at 14 in wide (one A0 column) so they can be included at \\linewidth with the text
at the same size as the poster body text.

  p_fig1_edit    one neuron's spike train: original / deletion / insertion / move
  p_summary      all 14 feedforward families: deletion vs. insertion vs. move at p = 0.5
  p_direction    the readout compares directions: deletion keeps the angle, insertion rotates it
  p_law          cosine -> accuracy law (1,170 conditions), no legend box
  p_depth        retention vs. depth, mean over families, directly labeled

Usage: python scripts/make_poster_simple_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fig1_v3 as sim  # noqa: E402
import make_poster_figures as mpf  # noqa: E402
from make_poster_figures import (C_STAR, DEPTH_FAMILIES, IMG, OP_COLOR, RES, W, X0,  # noqa: E402
                                 load_depth_families, load_rel_at, read_csv, shd_geometry_data,
                                 toy_edit)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Wedge  # noqa: E402
from scipy.stats import norm  # noqa: E402

OUT = IMG / "poster"
INK, MUTED, FAINT = "#1A1A1A", "#6B6A65", "#B4B2A9"
T = dict(width=14.0, fs=28, lw=4.0, ms=14, tick=26, legend=26, small=26)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", transparent=True)
    plt.close(fig)
    print(f"  poster/{name}.pdf")


def fig1_edit() -> None:
    rng = np.random.default_rng(5)
    n_t = 36
    s = np.zeros((1, n_t), bool)
    s[0, rng.choice(n_t, 12, replace=False)] = True
    rows = [("Original", None, INK)]
    rows += [("Delete", "deletion", OP_COLOR["deletion"]),
             ("Insert", "insertion", OP_COLOR["insertion"]),
             ("Move", "swap_uniform", "#7F77DD")]
    fig, ax = plt.subplots(figsize=(T["width"], 4.0))
    note = {None: "12 spikes", "deletion": "6 removed", "insertion": "6 added",
            "swap_uniform": "6 moved"}
    for i, (label, op, col) in enumerate(rows):
        y = len(rows) - 1 - i
        if op is None:
            kept, dele, ins = s, np.zeros_like(s), np.zeros_like(s)
        else:
            kept, dele, ins = toy_edit(s, op, 0.5, np.random.default_rng(7 + i))
        for x in np.flatnonzero(kept[0]):
            ax.plot([x, x], [y - 0.32, y + 0.32], color="#8A8880" if op else INK, lw=6,
                    solid_capstyle="butt")
        for x in np.flatnonzero(dele[0]):
            ax.plot([x, x], [y - 0.32, y + 0.32], color="#CBD5E1", lw=6, solid_capstyle="butt")
            ax.plot(x, y, "x", color=MUTED, ms=16, mew=3)
        for x in np.flatnonzero(ins[0]):
            ax.plot([x, x], [y - 0.32, y + 0.32], color=col, lw=6, solid_capstyle="butt")
        ax.text(-1.5, y, label, ha="right", va="center", color=col, fontweight="bold",
                fontsize=T["fs"])
        ax.text(n_t + 0.8, y, note[op], ha="left", va="center", color=col, fontsize=T["small"])
        ax.axhline(y - 0.5, color="#CBD5E1", lw=1.5) if i < len(rows) - 1 else None
    ax.annotate("", xy=(n_t - 1, -0.95), xytext=(0, -0.95),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=3))
    ax.text(n_t / 2, -1.15, "time", ha="center", va="top", color=MUTED, fontsize=T["small"])
    ax.set_xlim(-1, n_t + 0.5)
    ax.set_ylim(-1.8, len(rows) - 0.4)
    ax.axis("off")
    fig.subplots_adjust(left=0.12, right=0.8, top=0.98, bottom=0.02)
    save(fig, "p_fig1_edit")


def lif() -> None:
    """Panel (a) of paper Fig. 1 (leaky integrate-and-fire primer), redrawn for the poster."""
    ta = 46
    t, v, out = sim.SIM["primer"]
    v = np.minimum(v, sim.VTH)
    m = t <= ta
    fig, ax = plt.subplots(figsize=(T["width"], 4.6))
    ax.plot(t[m], v[m], color=INK, lw=5)
    ax.axhline(1.0, color=MUTED, ls="--", lw=3)
    lo, hi = 1.32, 1.72
    ax.vlines([o for o in out if o <= ta], lo, hi, color=INK, lw=6)
    ax.vlines(sim.PRIMER, -0.75, -0.35, color=INK, lw=6)
    arrow = dict(arrowstyle="->", color=MUTED, lw=3, shrinkA=2, shrinkB=2)
    mid = (lo + hi) / 2
    ax.annotate("fire", xy=(10.8, mid), xytext=(14, mid), arrowprops=arrow, va="center",
                fontsize=T["small"])
    ax.annotate("reset", xy=(10.4, 0.3), xytext=(13.5, 0.3), arrowprops=arrow, va="center",
                fontsize=T["small"])
    ax.annotate("integrate", xy=(27.25, 0.55), xytext=(29.0, 1.2), arrowprops=arrow,
                va="center", fontsize=T["small"])
    ax.annotate("leak", xy=(35, 0.34), xytext=(38, 0.72), arrowprops=arrow, va="center",
                fontsize=T["small"])
    ax.set_xlim(0, ta)
    ax.set_ylim(-1.0, 1.85)
    ax.set_yticks([-0.55, 0, 1, mid], ["input", "0", r"$V_{\mathrm{th}}$", "output"],
                  fontsize=T["tick"])
    ax.set_xticks([])
    ax.set_xlabel("time", fontsize=T["small"], labelpad=14)
    ax.set_ylabel("membrane potential", fontsize=T["small"])
    fig.subplots_adjust(left=0.13, right=0.99, top=0.98, bottom=0.1)
    save(fig, "p_lif")


def summary() -> None:
    rel = load_rel_at(0.5)
    # all 14 feedforward rate-coded families (same list as the paper's table); every row is an MLP,
    # so the "(MLP)" suffix is dropped; dagger = balanced accuracy (class-imbalanced data)
    rows = [(label.replace(" (MLP)", ""), exp, chance) for label, exp, chance in mpf.HOLDS]
    ops = [("deletion", "o", "delete"), ("insertion", "s", "insert"),
           ("swap_uniform", "X", "move")]
    cols = {"deletion": OP_COLOR["deletion"], "insertion": OP_COLOR["insertion"],
            "swap_uniform": "#7F77DD"}
    n = len(rows)
    fig, ax = plt.subplots(figsize=(T["width"], 6.8))
    for i, (label, exp, chance) in enumerate(rows):
        y = n - 1 - i
        v = {op: float(np.clip(rel(exp, op, chance), -0.05, 1.05)) for op, _, _ in ops}
        ax.plot([min(v.values()), max(v.values())], [y, y], color="#CBD5E1", lw=5,
                solid_capstyle="round", zorder=1)
        for op, m, _ in ops:
            ax.plot(v[op], y, marker=m, color=cols[op], ms=17, ls="", zorder=3)
    for op, _, word in ops:  # direct labels above the first row
        y = n - 1
        x = np.clip(rel(rows[0][1], op, rows[0][2]), -0.05, 1.05)
        ax.text(x, y + 0.55, word, ha="center", va="bottom", color=cols[op],
                fontweight="bold", fontsize=T["small"])
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=26)
    ax.tick_params(axis="y", length=0, pad=22)
    ax.axvline(1, color=MUTED, ls="--", lw=2)
    ax.set_xlim(-0.08, 1.12)
    ax.set_ylim(-0.6, n + 0.5)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["chance", "0.5", "clean"], fontsize=T["tick"])
    ax.set_xlabel("relative accuracy at $p=0.5$", fontsize=T["fs"])
    fig.subplots_adjust(left=0.21, right=0.97, top=0.98, bottom=0.17)
    save(fig, "p_summary")


def direction() -> None:
    _, _, cos, _ = shd_geometry_data()
    th_del = np.degrees(np.arccos(cos["deletion"]))
    th_ins = np.degrees(np.arccos(cos["insertion"]))
    th_b = np.degrees(np.arccos(C_STAR))
    fig, ax = plt.subplots(figsize=(T["width"], 5.6))
    P = lambda ang, r: (r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang)))  # noqa: E731
    ax.add_patch(Wedge((0, 0), 1.4, th_b, 85, fc="#FCEBEB", ec="none", zorder=0))
    ax.plot([0, P(th_b, 1.45)[0]], [0, P(th_b, 1.45)[1]], color=MUTED, ls="--", lw=3, zorder=1)
    ax.text(*P(th_b - 1.5, 1.5), "decision boundary", color=MUTED, fontsize=T["small"],
            ha="left", va="top")
    ax.text(*P(75, 1.0), "wrong class", color=OP_COLOR["insertion"], fontsize=T["small"],
            ha="center", va="center", style="italic")

    def arrow(angle, length, color):
        ax.add_patch(FancyArrowPatch((0, 0), P(angle, length), arrowstyle="-|>",
                                     mutation_scale=50, lw=7, color=color, shrinkA=0, shrinkB=0,
                                     zorder=3))

    def arc(angle, radius, color):
        t = np.radians(np.linspace(0, angle, 50))
        ax.plot(radius * np.cos(t), radius * np.sin(t), color=color, lw=4, zorder=2)

    arrow(0, 1.3, INK)
    arrow(th_del, 0.7, OP_COLOR["deletion"])
    arrow(th_ins, 1.3, OP_COLOR["insertion"])
    arc(th_del, 0.3, OP_COLOR["deletion"])
    arc(th_ins, 0.55, OP_COLOR["insertion"])
    ax.text(1.36, 0, "clean", color=INK, fontsize=T["fs"], fontweight="bold", va="center")
    ax.text(P(th_del, 0.7)[0] + 0.06, P(th_del, 0.7)[1] - 0.02,
            f"deletion: shorter, small turn\ncosine {cos['deletion']:.2f}",
            color=OP_COLOR["deletion"], fontsize=T["small"], fontweight="bold", va="top")
    ax.text(P(th_ins, 1.3)[0] + 0.06, P(th_ins, 1.3)[1] + 0.02,
            f"insertion: large turn\ncosine {cos['insertion']:.2f}",
            color=OP_COLOR["insertion"], fontsize=T["small"], fontweight="bold", va="bottom")
    ax.set_xlim(-0.05, 2.75)
    ax.set_ylim(-0.1, 1.42)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.set_size_inches(T["width"], 5.0)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, "p_direction")


def law() -> None:
    rows = read_csv(RES / "cosine_accuracy_law" / "condition_predictions.csv")
    col = dict(OP_COLOR)
    col["del_countmatched"] = OP_COLOR["deletion"]
    col["swap_uniform"] = "#7F77DD"
    mk = {"deletion": "o", "del_countmatched": "o", "ins_proportional": "^",
          "insertion": "s", "swap_uniform": "X"}
    fig, ax = plt.subplots(figsize=(T["width"], 6.0))
    for op in ("del_countmatched", "deletion", "ins_proportional", "insertion", "swap_uniform"):
        sel = [r for r in rows if r["op"] == op]
        ax.scatter([float(r["cosine"]) for r in sel], [float(r["rel"]) for r in sel], s=130,
                   marker=mk[op], color=col[op], alpha=0.38, edgecolor="none")
    cs = np.linspace(0.0, 0.999, 400)
    ax.plot(cs, norm.cdf((cs / np.sqrt(1 - cs**2) - X0) / W), color=INK, lw=6)
    ax.axvline(C_STAR, color=MUTED, ls="--", lw=3)
    ax.text(C_STAR - 0.02, 0.9, "collapse\nthreshold", ha="right", va="top", color=INK,
            fontsize=T["small"], zorder=10,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="none", alpha=1.0))
    for k, (word, op) in enumerate([("deletion (random or equal per neuron)", "deletion"),
                                    ("rate-prop. insertion", "ins_proportional"),
                                    ("uniform insertion", "insertion"), ("move", "swap_uniform")]):
        ax.text(0.03, 1.02 - 0.12 * k, f"{word}", color=col[op], fontweight="bold",
                fontsize=T["small"], va="top")
    ax.text(0.98, 0.04, "$r=0.90$", ha="right", va="bottom", fontsize=T["fs"], color=INK)
    ax.set_xlabel("centered cosine between clean and edited rates", fontsize=T["fs"])
    ax.set_ylabel("relative accuracy", fontsize=T["fs"])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.15, 1.1)
    ax.set_yticks([0, 0.5, 1])
    fig.subplots_adjust(left=0.11, right=0.98, top=0.98, bottom=0.2)
    save(fig, "p_law")


def depth() -> None:
    data = load_depth_families()
    depths = np.array([2, 3, 4])
    mean = {op: np.array([np.mean([100 * data[(f, d)]["ret"][op] for f, _ in DEPTH_FAMILIES])
                          for d in depths])
            for op in ("deletion", "insertion")}
    fig, ax = plt.subplots(figsize=(T["width"], 6.8))
    ax.fill_between(depths, mean["insertion"], mean["deletion"], color="#CBD5E1", alpha=0.55,
                    lw=0, zorder=0)
    labels = {"deletion": "deletion", "ins_proportional": "rate-prop. insertion",
              "insertion": "uniform insertion"}
    for op, m in mean.items():
        ax.plot(depths, m, color=OP_COLOR[op], lw=7, marker="o", ms=20, zorder=3)
        ax.text(4.15, m[-1], f"{labels[op]}  {m[-1]:.0f}%", color=OP_COLOR[op],
                fontsize=T["small"], fontweight="bold", va="center")
    for d, hi, lo in zip(depths, mean["deletion"], mean["insertion"]):
        ax.text(d, (hi + lo) / 2, f"gap\n{hi - lo:.0f} pts", ha="center", va="center",
                fontsize=T["small"], color=INK, fontweight="bold", zorder=4)
    ax.axhline(100, color=MUTED, ls=":", lw=3)
    ax.set_xticks(depths)
    ax.set_xlim(1.55, 5.7)
    ax.set_ylim(20, 105)
    ax.set_xlabel("hidden layers", fontsize=T["fs"])
    ax.set_ylabel("accuracy kept (%)", fontsize=T["fs"])
    fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.22)
    save(fig, "p_depth")


if __name__ == "__main__":
    mpf.setup(T)
    for f in (lif, fig1_edit, summary, direction, law, depth):
        f()
