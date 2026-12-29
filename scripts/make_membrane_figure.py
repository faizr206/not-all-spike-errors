"""Paper Figure 1: what each spike edit does to a receiving LIF neuron.

Toy simulation using the paper's update rule (leak 0.9, threshold 1, hard reset).
Each panel edits the same presynaptic raster with the repo's toy_edit() and drives
one receiving neuron. Grey trace = clean run, coloured trace = edited run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from make_poster_figures import OP_COLOR, toy_edit  # noqa: E402

OUT = REPO / "report" / "image" / "paper"
MM = 1 / 25.4
INK, MUTED, GHOST, PALE, RULE = "#1A1A1A", "#6B6A65", "#B9B7AF", "#B5D4F4", "#E4E2DA"
P, LEAK, THETA, TOP = 0.5, 0.9, 1.0, 1.42
N_PRE, T = 6, 36
RATES = np.array([0.24, 0.19, 0.13, 0.08, 0.04, 0.02])
WEIGHT = 0.42

PANELS = [
    ("clean", "clean", None),
    ("deletion", "uniform deletion", None),
    ("del_countmatched", "count-matched del.", None),
    ("ins_proportional", "rate-prop. insertion", OP_COLOR["ins_proportional"]),
    ("insertion", "uniform insertion", OP_COLOR["insertion"]),
    ("swap_uniform", "swap", OP_COLOR["insertion"]),
]


def lif(raster: np.ndarray):
    """Paper's discrete LIF: v <- leak*v + input; spike if v > theta; hard reset."""
    v, peak, spikes = 0.0, np.zeros(T), np.zeros(T, dtype=bool)
    for t in range(T):
        v = LEAK * v + WEIGHT * raster[:, t].sum()
        peak[t] = v
        if v > THETA:
            spikes[t] = True
            v = 0.0
    return peak, spikes


def trace(peak: np.ndarray, spikes: np.ndarray):
    """Polyline with a drawn spike and reset at each firing step."""
    xs, ys = [-1], [0.0]
    for t in range(T):
        xs.append(t)
        ys.append(min(peak[t], THETA))
        if spikes[t]:
            xs += [t, t]
            ys += [TOP, 0.0]
    return xs, ys


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7.5, "pdf.fonttype": 42,
    })
    S = np.random.default_rng(5).random((N_PRE, T)) < RATES[:, None]
    clean_peak, clean_spk = lif(S)
    cx, cy = trace(clean_peak, clean_spk)

    fig = plt.figure(figsize=(160 * MM, 88 * MM))
    outer = fig.add_gridspec(2, 3, left=0.055, right=0.995, top=0.945, bottom=0.085,
                             hspace=0.3, wspace=0.09)
    for i, (op, title, ins_col) in enumerate(PANELS):
        sub = outer[i // 3, i % 3].subgridspec(2, 1, height_ratios=[1, 1.75], hspace=0.06)
        ar, av = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        if op == "clean":
            kept, dele, ins = S, np.zeros_like(S), np.zeros_like(S)
        else:
            kept, dele, ins = toy_edit(S, op, P, np.random.default_rng(20 + i))
        col = INK if op == "clean" else OP_COLOR[op]
        for mask, c in ((kept, INK), (dele, PALE), (ins, ins_col)):
            if c is not None and mask.any():
                y, x = np.nonzero(mask)
                ar.plot(x, y, "|", color=c, ms=3.1, mew=1.25)
        ar.set_xlim(-1, T), ar.set_ylim(N_PRE - 0.4, -0.6), ar.axis("off")
        peak, spk = lif(kept | ins)
        if op != "clean":
            av.plot(cx, cy, color=GHOST, lw=0.8, solid_joinstyle="round")
        x, y = trace(peak, spk)
        av.plot(x, y, color=col, lw=0.95, solid_joinstyle="round")
        av.axhline(THETA, color=MUTED, lw=0.5, ls=(0, (3, 2)))
        av.set_xlim(-1, T), av.set_ylim(-0.04, TOP + 0.04)
        av.set_yticks([0, 1]), av.set_xticks([0, 15, 30] if i >= 3 else [])
        av.tick_params(length=2, width=0.5, colors=MUTED, pad=1.5)
        if i % 3:
            av.set_yticklabels([])
        else:
            av.set_yticklabels(["0", r"$\theta$"])
            av.set_ylabel("membrane $v$", color=MUTED, labelpad=0)
        if i >= 3:
            av.set_xlabel("time step", color=MUTED, labelpad=1)
        for s in ("top", "right"):
            av.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            av.spines[s].set_linewidth(0.5), av.spines[s].set_color(MUTED)
        ar.set_title(f"{title}", loc="left", color=col, fontsize=8, fontweight="bold", pad=1.5)
        ar.text(1, 1.04, f"output spikes: {int(spk.sum())}", transform=ar.transAxes, ha="right",
                va="bottom", color=MUTED, fontsize=6.5)
    fig.savefig(OUT / "fig_membrane_edits.pdf")
    print("input spikes", int(S.sum()), "clean output", int(clean_spk.sum()))


if __name__ == "__main__":
    main()
