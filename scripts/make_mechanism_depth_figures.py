#!/usr/bin/env python
"""Paper figures for the floor mechanism and the edit equations' depth test.

  fig_floor      results/insertion_mechanism/{drive_split,conditions,models}.csv
  fig_eq_depth   results/edit_equation/conditions.csv

Writes report/image/paper/<name>.pdf and PNG previews in logs/figure_preview/.
Run on a compute node: sbatch --wrap="python scripts/make_mechanism_depth_figures.py"
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_poster_figures as mp  # noqa: E402

RES = ROOT / "results"
PREVIEW = ROOT / "logs" / "figure_preview"
T = mp.TARGETS["paper"]
P = 0.5


def finish(fig, name: str) -> None:
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(PREVIEW / f"{name}.png", dpi=170)
    mp.save(fig, "paper", name)


def fig_floor() -> None:
    mech = RES / "insertion_mechanism"
    split = pd.read_csv(mech / "drive_split.csv")
    split = split[(split.op == "insertion") & np.isclose(split.level, P)]
    split = split.groupby("model")[["acc_clean", "acc_floor", "acc_noise", "acc_both"]].mean()
    chance = pd.read_csv(mech / "models.csv").set_index("model").chance
    cond = pd.read_csv(mech / "conditions.csv")
    cond = cond[np.isclose(cond.level, P)]
    acc = cond.groupby(["model", "op"]).accuracy.mean()
    clean = cond.groupby("model").clean_accuracy.first()
    mlps = [m for m in split.index if m.endswith(("mlp", "_d3", "_d4"))]
    rel = lambda m, a, c: (a - chance[m]) / (c - chance[m])
    part = {k: {m: rel(m, split.loc[m, f"acc_{k}"], split.loc[m, "acc_clean"]) for m in mlps}
            for k in ("floor", "noise", "both")}
    damage = np.array([1 - part["floor"][m] for m in mlps])
    gap = np.array([rel(m, acc[(m, "deletion")], clean[m]) - rel(m, acc[(m, "insertion")], clean[m])
                    for m in mlps])
    rho = spearmanr(damage, gap).statistic
    print(f"floor figure: {len(mlps)} MLPs, Spearman {rho:.3f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(T["width"], 2.6), constrained_layout=True,
                               gridspec_kw=dict(width_ratios=[1.15, 1]))
    styles = [("floor", "floor only", mp.OP_COLOR["insertion"]),
              ("noise", "placement noise only", "#B4B2A9"),
              ("both", "both (the edit)", "#444441")]
    examples = [("SHD", "shd_matched_lif_mlp"), ("SSC", "ssc_matched_lif_mlp")]
    for j, (key, label, color) in enumerate(styles):
        xs = np.arange(len(examples)) + (j - 1) * 0.26
        vals = [part[key][m] for _, m in examples]
        a.bar(xs, vals, 0.24, color=color, label=label)
        for x, v in zip(xs, vals):
            a.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=T["small"])
    a.set_xticks(range(len(examples)), [n for n, _ in examples])
    a.set_ylim(0, 1.42)
    a.set_yticks([0, 0.5, 1.0])
    a.set_ylabel("relative accuracy")
    a.legend(frameon=False, loc="upper left", fontsize=T["small"])
    a.set_title("(a) one part at a time", loc="left", fontsize=T["fs"])
    b.scatter(damage, gap, s=T["ms"] ** 2, color=mp.OP_COLOR["insertion"], alpha=0.8, edgecolors="none")
    b.set_xlabel("damage from the floor alone")
    b.set_ylabel("deletion $-$ insertion gap")
    b.text(0.04, 0.95, f"Spearman $\\rho$ = {rho:.2f}", transform=b.transAxes, va="top",
           fontsize=T["small"])
    b.set_title("(b) 20 MLPs", loc="left", fontsize=T["fs"])
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    finish(fig, "fig_floor")


def fig_eq_depth() -> None:
    d = pd.read_csv(RES / "edit_equation" / "conditions.csv")
    d = d[np.isclose(d.level, P)]
    mean = d.groupby(["op", "depth"]).mean(numeric_only=True)
    depths = [2, 3, 4]
    series = [("simulated edits", "all_sim_cos", "rel_sim", "-", "o"),
              ("mean terms passed through", "all_mean_cos", "rel_mean_prop", "--", "s"),
              ("per-layer noise added up", "cos_compose", "rel_from_cos_compose", ":", "^")]
    ops = [("deletion", "Deletion"), ("insertion", "Insertion")]
    fig, axes = plt.subplots(1, 2, figsize=(T["width"], 2.8), constrained_layout=True)
    for ax, col, ylabel, title in ((axes[0], 1, "centered cosine", "(a) direction of the code"),
                                   (axes[1], 2, "relative accuracy", "(b) accuracy")):
        for op, name in ops:
            for label, ck, ak, ls, marker in series:
                key = ck if col == 1 else ak
                ax.plot(depths, [mean.loc[(op, k), key] for k in depths], ls=ls, marker=marker,
                        color=mp.OP_COLOR[op], lw=T["lw"], ms=T["ms"],
                        mfc="white" if ls != "-" else mp.OP_COLOR[op])
        ax.set_xticks(depths)
        ax.set_xlabel("depth (hidden layers)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.03)
        ax.set_title(title, loc="left", fontsize=T["fs"])
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], color=mp.OP_COLOR[op], lw=3, label=name) for op, name in ops]
    handles += [plt.Line2D([], [], color="0.25", ls=ls, marker=m, ms=T["ms"], label=label,
                           mfc="white" if ls != "-" else "0.25") for label, _, _, ls, m in series]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False,
               fontsize=T["small"])
    finish(fig, "fig_eq_depth")


if __name__ == "__main__":
    mp.setup(T)
    fig_floor()
    fig_eq_depth()
