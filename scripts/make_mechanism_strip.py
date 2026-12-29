"""Poster mechanism figure, design E: one row per edit, one dot per family, median marked.

Same data as make_mechanism_pooled.py (relative accuracy at p = 0.5, 14 feedforward rate-coded
families). The rate-proportional move comes from results/proportional_move_sweep/summary.csv
(scripts/run_proportional_move_sweep.py, all 14 families) when complete; otherwise it falls back
to the 3 SHD models in results/<exp>/gain_swap_mitigation/ and marks the row. Shows the spread
behind each median.
Writes report/image/poster/p_mech_E.pdf.   Usage: python scripts/make_mechanism_strip.py
"""
from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_mechanism_variants as mv  # noqa: E402
import make_mechanism_pooled as mp  # noqa: E402
import make_poster_figures as mpf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROWS = [  # op, label, count note, group
    ("deletion", "delete half", "count $-50\\%$", "kept"),
    ("ins_proportional", "add 50%, rate-prop.", "count $+50\\%$", "kept"),
    ("swap_proportional", "move 50%, rate-prop.$^\\dagger$", "count same", "kept"),
    ("insertion", "add 50%, uniform", "count $+50\\%$", "rot"),
    ("swap_uniform", "move 50%, uniform", "count same", "rot"),
]


PROP_MOVE = mpf.RES / "proportional_move_sweep" / "summary.csv"


def prop_move_all() -> list | None:
    """Relative accuracy (%) of the rate-proportional move at p=0.5 for all 14 families, or None."""
    if not PROP_MOVE.exists():
        return None
    rel = {r["experiment"]: float(r["relative_accuracy"]) for r in mpf.read_csv(PROP_MOVE)
           if r["op"] == "swap_proportional" and abs(float(r["level"]) - 0.5) < 1e-9}
    exps = [exp.removeprefix("bal:") for _, exp, _ in mpf.HOLDS]
    return [100 * rel[e] for e in exps] if all(e in rel for e in exps) else None


def per_family() -> dict:
    rel = mpf.load_rel_at(0.5)
    out = {op: [100 * rel(exp, op, ch) for _, exp, ch in mpf.HOLDS]
           for op in ("deletion", "ins_proportional", "insertion", "swap_uniform")}
    full = prop_move_all()
    if full is not None:
        out["swap_proportional"] = full
        return out
    vals = []
    for exp, chance in mp.SHD3:
        rows = [r for r in mpf.read_csv(mpf.RES / exp / "gain_swap_mitigation" / "swap_and_recentering.csv")
                if r["op"] == "swap_proportional" and abs(float(r["level"]) - 0.5) < 1e-9]
        clean = [float(r["clean_accuracy"]) for r in mpf.read_csv(
            mpf.RES / "asymmetry_sweep_summary" / "all_experiments_scope_all.csv")
            if r["experiment"] == exp and r["op"] == "deletion"][:1]
        clean = clean[0] if clean else 0.6992049469964664
        vals.append(100 * (st.mean(float(r["accuracy_raw"]) for r in rows) - chance) / (clean - chance))
    out["swap_proportional"] = vals
    return out


def main() -> None:
    T = mv.T
    mpf.setup(dict(mpf.TARGETS["poster"], **T))
    data = per_family()
    partial = len(data["swap_proportional"]) < len(data["deletion"])
    cols = {"deletion": mv.COL["deletion"], "ins_proportional": mv.COL["ins_proportional"],
            "swap_proportional": mv.COL["swap_proportional"], "insertion": mv.COL["insertion"],
            "swap_uniform": mv.COL["swap_uniform"]}
    rng = np.random.default_rng(3)
    ys = [0, 1, 2, 3.45, 4.45]
    fig, ax = plt.subplots(figsize=(T["width"], 7.8))
    ax.axvspan(0, 100, ymin=0, ymax=1, color="none")
    for (op, lab, note, grp), y in zip(ROWS, ys):
        if not partial:
            lab = lab.replace("$^\\dagger$", "")
        v = np.array(data[op])
        ax.plot([0, 100], [y, y], color="#E2E8F0", lw=2, zorder=0)
        ax.scatter(v, y + rng.uniform(-0.17, 0.17, len(v)), s=170, color=cols[op], alpha=0.35,
                   edgecolor="none", zorder=2)
        med = np.median(v)
        ax.plot([med, med], [y - 0.34, y + 0.34], color=cols[op], lw=9, solid_capstyle="round", zorder=4)
        ax.text(med + (2.2 if med < 80 else -2.2), y - 0.44, f"{med:.0f}%", color=cols[op],
                fontsize=T["fs"], fontweight="bold", ha="left" if med < 80 else "right", va="center",
                zorder=5)
        ax.text(-2, y - 0.08, lab, ha="right", va="center", fontsize=26, color=cols[op],
                fontweight="bold")
        ax.text(-2, y + 0.3, note, ha="right", va="center", fontsize=26, color=mv.INK)
    ax.axvline(100, color=mv.INK, lw=2, ls="--")
    ax.axvline(0, color="0.55", lw=2, ls=(0, (1, 2)))
    ax.text(100, -0.85, "clean", ha="center", fontsize=26, color=mv.INK)
    ax.text(0, -0.85, "chance", ha="center", fontsize=26, color=mv.INK)
    ax.axhline(2.72, color="0.8", lw=2)
    ax.text(103, 1.0, "direction\nkept", fontsize=T["small"], color=mv.KEPT, fontweight="bold",
            va="center", ha="left", linespacing=0.95)
    ax.text(103, 3.95, "direction\nrotated", fontsize=T["small"], color=mv.OP_COLOR["insertion"],
            fontweight="bold", va="center", ha="left", linespacing=0.95)
    ax.set_xlim(0, 100)
    ax.set_ylim(5.0, -1.1)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=26)
    for s in ("left", "top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("relative accuracy at $p=0.5$ (% of clean)", fontsize=26)
    if partial:
        fig.text(0.99, 0.005, "$^\\dagger$ 3 SHD models only", ha="right", fontsize=26,
                 color=mv.INK)
    fig.subplots_adjust(left=0.33, right=0.87, top=0.97, bottom=0.24)
    mv.PREVIEW = None
    mv.save(fig, "p_mech_E")


if __name__ == "__main__":
    main()
