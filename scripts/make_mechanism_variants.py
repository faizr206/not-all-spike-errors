"""Alternative designs for the poster's mechanism figure ("placement, not count").

Same message and data as `fig_mechanism` in make_poster_figures.py: SHD LIF MLP at p = 0.5,
five edits with matched budgets, grouped by whether they keep the direction of the rate code.

  p_mech_A  slope chart: uniform -> rate-proportional placement, for adding and for moving
  p_mech_B  2x2 tiles: add / move x uniform / rate-proportional, deletion as a reference strip
  p_mech_C  the five edits on the cosine -> accuracy curve
  p_mech_D  last-layer rate profiles: shape kept vs flattened (four edits with saved profiles)
  p_mech_A2 dumbbell rows delete / add / move: uniform -> rate-proportional, deletion one point
  p_mech_B2 tiles with a deletion row on top (one wide tile: random loss is already proportional)
  p_mech_B3 tiles with one column per count change (delete / add / move), deletion one tall tile

Accuracy and cosine: results/shd_matched_lif_mlp/gain_swap_mitigation/swap_and_recentering.csv
(3 repeats). Profiles (D): results/shd_matched_lif_mlp/asymmetry_analysis/arrays.npz.

Writes report/image/poster/p_mech_{A,B,C,D}.pdf (14 in wide, like the other p_* figures) and,
with --preview DIR, PNG previews plus a contact sheet into DIR.

Usage: python scripts/make_mechanism_variants.py [--preview DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_poster_figures as mpf  # noqa: E402
from make_poster_figures import C_STAR, IMG, OP_COLOR, RES, W, X0, read_csv  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy.stats import norm  # noqa: E402

OUT = IMG / "poster"
INK, MUTED, FAINT = "#1A1A1A", "#6B6A65", "#B4B2A9"
T = dict(width=14.0, fs=28, lw=4.0, ms=14, tick=26, legend=26, small=26)
CLEAN, CHANCE = 0.6992049469964664, 0.05
KEPT = "#475569"
COL = {"deletion": OP_COLOR["deletion"], "ins_proportional": OP_COLOR["ins_proportional"],
       "swap_proportional": KEPT, "insertion": OP_COLOR["insertion"], "swap_uniform": "#7F77DD"}
PREVIEW: Path | None = None


def stats() -> dict:
    rows = read_csv(RES / "shd_matched_lif_mlp" / "gain_swap_mitigation" / "swap_and_recentering.csv")
    out = {}
    for op in COL:
        sel = [r for r in rows if r["op"] == op and abs(float(r["level"]) - 0.5) < 1e-9]
        out[op] = (100 * np.mean([float(r["accuracy_raw"]) for r in sel]),
                   np.mean([float(r["cosine_centered"]) for r in sel]))
    return out


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", transparent=True)
    if PREVIEW is not None:
        PREVIEW.mkdir(parents=True, exist_ok=True)
        fig.savefig(PREVIEW / f"{name}.png", dpi=40, facecolor="#FAF8F3")
    plt.close(fig)
    print(f"  poster/{name}.pdf")


def ref_lines(ax, horizontal: bool = True) -> None:
    line = ax.axhline if horizontal else ax.axvline
    line(100 * CLEAN, color=INK, ls="--", lw=2.5, zorder=0)
    line(100 * CHANCE, color=MUTED, ls=":", lw=2.5, zorder=0)


# ---------------------------------------------------------------- A: slope chart
def mech_a(s: dict) -> None:
    fig, ax = plt.subplots(figsize=(T["width"], 7.0))
    ref_lines(ax)
    d = s["deletion"][0]
    ax.axhline(d, color=COL["deletion"], lw=3, ls=(0, (6, 3)), zorder=1, alpha=0.8)
    ax.text(-0.72, 100 * CLEAN + 1.2, f"clean {100 * CLEAN:.0f}%", va="bottom", ha="left",
            color=INK, fontsize=T["small"])
    ax.text(-0.72, d - 1.5, f"delete half {d:.0f}%", va="top", ha="left",
            color=COL["deletion"], fontsize=T["small"], fontweight="bold")
    ax.text(1.68, 100 * CHANCE + 1.2, "chance", va="bottom", ha="right", color=MUTED,
            fontsize=T["small"])
    pairs = [("add 50% more", "insertion", "ins_proportional"),
             ("move 50%", "swap_uniform", "swap_proportional")]
    for name, uni, prop in pairs:
        (a0, c0), (a1, c1) = s[uni], s[prop]
        ax.annotate("", xy=(1, a1), xytext=(0, a0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.9,head_width=0.45",
                                    color=FAINT, lw=7, shrinkA=22, shrinkB=22), zorder=2)
        ax.plot(0, a0, "o", ms=30, color=COL[uni], zorder=3)
        ax.plot(1, a1, "o", ms=30, color=COL[prop], zorder=3)
        ax.text(-0.09, a0, f"{name}\n{a0:.0f}%", ha="right", va="center", color=COL[uni],
                fontsize=T["small"], fontweight="bold", linespacing=0.95)
        ax.text(1.09, a1 + (1.5 if uni == "insertion" else -1.5), f"{a1:.0f}%", ha="left",
                va="center", color=COL[prop],
                fontsize=T["fs"], fontweight="bold")
        mid = (a0 + a1) / 2
        ax.text(0.5, mid + (4 if uni == "insertion" else -4), f"+{a1 - a0:.0f} pts",
                ha="center", va="center", color=INK, fontsize=T["small"],
                bbox=dict(boxstyle="round,pad=0.25", fc="#FAF8F3", ec="none"))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["uniform\n(direction rotated)", "rate-proportional\n(direction kept)"],
                       fontsize=T["fs"])
    ax.get_xticklabels()[0].set_color(OP_COLOR["insertion"])
    ax.get_xticklabels()[1].set_color(KEPT)
    ax.tick_params(axis="x", length=0, pad=12)
    ax.set_xlim(-0.75, 1.7)
    ax.set_ylim(0, 80)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("test accuracy (%)", fontsize=T["fs"])
    ax.spines["bottom"].set_visible(False)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.2)
    save(fig, "p_mech_A")


# ---------------------------------------------------------------- B: 2x2 tiles
def mech_b(s: dict) -> None:
    fig, ax = plt.subplots(figsize=(T["width"], 7.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    def tile(x, y, w, h, op, title=None):
        acc, cos = s[op]
        alpha = 0.10 + 0.55 * acc / (100 * CLEAN)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc=COL[op], alpha=alpha, ec="none"))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc="none", ec=COL[op], lw=3))
        ax.text(x + w / 2, y + h * 0.58, f"{acc:.0f}%", ha="center", va="center",
                fontsize=56, fontweight="bold", color=COL[op])
        ax.text(x + w / 2, y + h * 0.2, f"cosine {cos:.2f}", ha="center", va="center",
                fontsize=T["small"], color=INK)
        if title:
            ax.text(x + 0.3, y + h - 0.25, title, ha="left", va="top", fontsize=T["small"],
                    color=INK)

    x0, cw, ch, gap = 2.9, 4.5, 2.35, 1.1
    ax.text(x0 + cw / 2, 7.25, "uniform", ha="center", va="center", fontsize=T["fs"],
            fontweight="bold", color=OP_COLOR["insertion"])
    ax.text(x0 + cw / 2, 6.8, "direction rotated", ha="center", va="center",
            fontsize=T["small"], color=MUTED)
    ax.text(x0 + cw + gap + cw / 2, 7.25, "rate-proportional", ha="center", va="center",
            fontsize=T["fs"], fontweight="bold", color=KEPT)
    ax.text(x0 + cw + gap + cw / 2, 6.8, "direction kept", ha="center", va="center",
            fontsize=T["small"], color=MUTED)
    rows = [("add\n50% more", "insertion", "ins_proportional", 3.85),
            ("move\n50%", "swap_uniform", "swap_proportional", 1.0)]
    for name, uni, prop, y in rows:
        ax.text(x0 - 0.3, y + ch / 2, name, ha="right", va="center", fontsize=T["fs"],
                fontweight="bold", color=INK, linespacing=0.95)
        tile(x0, y, cw, ch, uni)
        tile(x0 + cw + gap, y, cw, ch, prop)
        ax.add_patch(FancyArrowPatch((x0 + cw - 0.15, y + ch / 2), (x0 + cw + gap + 0.15, y + ch / 2),
                                     arrowstyle="-|>,head_length=0.6,head_width=0.35",
                                     color=INK, lw=3, zorder=5, mutation_scale=30))
    d, dc = s["deletion"]
    ax.text(7.5, 0.35, f"same number of edited spikes in every tile   $\\cdot$   delete half: {d:.0f}%"
            f"   $\\cdot$   clean: {100 * CLEAN:.0f}%", ha="center", va="center",
            fontsize=T["small"] - 4, color=MUTED)
    save(fig, "p_mech_B")


# ---------------------------------------------------------------- A2: dumbbell with deletion
def mech_a2(s: dict) -> None:
    """Rows delete / add / move; uniform -> rate-proportional arrows. Random deletion removes
    each spike with the same probability, so in expectation it is already rate-proportional."""
    fig, ax = plt.subplots(figsize=(T["width"], 7.2))
    ax.axvline(100 * CLEAN, color=INK, ls="--", lw=2.5, zorder=0)
    ax.axvline(100 * CHANCE, color=MUTED, ls=":", lw=2.5, zorder=0)
    ax.text(100 * CLEAN, 3.75, "clean", ha="center", va="bottom", fontsize=T["small"], color=INK)
    ax.text(100 * CHANCE, 3.75, "chance", ha="center", va="bottom", fontsize=T["small"],
            color=MUTED)
    rows = [(2.8, "delete\nhalf", "count $-50\\%$", None, "deletion"),
            (1.4, "add\n50%", "count $+50\\%$", "insertion", "ins_proportional"),
            (0.0, "move\n50%", "count same", "swap_uniform", "swap_proportional")]
    for y, name, count, uni, prop in rows:
        ax.text(-3, y + 0.1, name, ha="right", va="center", fontsize=T["fs"], fontweight="bold",
                color=COL[prop if uni else "deletion"], linespacing=0.95)
        ax.text(-3, y - 0.42, count, ha="right", va="center", fontsize=T["small"] - 4, color=MUTED)
        a1 = s[prop][0]
        if uni is None:
            ax.plot(a1, y, "o", ms=34, color=COL[prop], zorder=3)
            ax.text(a1 - 3, y, f"{a1:.0f}%", ha="right", va="center", fontsize=T["fs"],
                    fontweight="bold", color=COL[prop])
            ax.text(a1 - 3, y - 0.42, "random loss already keeps each neuron's share",
                    ha="right", va="center", fontsize=T["small"] - 4, color=COL[prop],
                    style="italic")
            continue
        a0 = s[uni][0]
        ax.annotate("", xy=(a1, y), xytext=(a0, y),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.8,head_width=0.4", color=FAINT,
                                    lw=8, shrinkA=20, shrinkB=20), zorder=2)
        ax.plot(a0, y, "o", ms=30, color=COL[uni], zorder=3)
        ax.plot(a1, y, "o", ms=34, color=COL[prop], zorder=3)
        ax.text(a0, y + 0.36, f"uniform {a0:.0f}%", ha="center", va="bottom",
                fontsize=T["small"], color=COL[uni], bbox=dict(boxstyle="round,pad=0.12", fc="#FAF8F3", ec="none"))
        ax.text(a1 + 2, y + 0.36, f"rate-prop. {a1:.0f}%", ha="right", va="bottom",
                fontsize=T["small"], fontweight="bold", color=COL[prop], bbox=dict(boxstyle="round,pad=0.12", fc="#FAF8F3", ec="none"))
    ax.set_xlim(-24, 80)
    ax.set_ylim(-0.75, 4.2)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("test accuracy at $p = 0.5$ (%), same number of edited spikes",
                  fontsize=T["small"])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.17)
    save(fig, "p_mech_A2")


def _tile(ax, s, x, y, w, h, op, note=None, big=56):
    acc, cos = s[op]
    alpha = 0.10 + 0.55 * acc / (100 * CLEAN)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=COL[op], alpha=alpha, ec="none"))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                fc="none", ec=COL[op], lw=3))
    if w > 6:   # wide tile: number and cosine on one line, note below
        cy = y + h / 2 + 0.3
        ax.text(x + w / 2 - 0.3, cy, f"{acc:.0f}%", ha="right", va="center", fontsize=big,
                fontweight="bold", color=COL[op])
        ax.text(x + w / 2 + 0.3, cy, f"cosine {cos:.2f}", ha="left", va="center",
                fontsize=T["small"] - 2, color=INK)
    else:
        cy = y + h / 2 + (0.35 if note else 0.1)
        ax.text(x + w / 2, cy + 0.15, f"{acc:.0f}%", ha="center", va="center", fontsize=big,
                fontweight="bold", color=COL[op])
        ax.text(x + w / 2, cy - 0.62, f"cosine {cos:.2f}", ha="center", va="center",
                fontsize=T["small"] - 2, color=INK)
    if note:
        ax.text(x + w / 2, y + 0.45 + 0.22 * note.count("\n"), note, ha="center", va="center",
                fontsize=T["small"] - 4,
                color=COL[op], style="italic", linespacing=0.95)


def _arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>,head_length=0.6,head_width=0.35",
                                 color=INK, lw=3, zorder=5, mutation_scale=30))


# ---------------------------------------------------------------- B2: tiles, deletion row on top
def mech_b2(s: dict) -> None:
    fig, ax = plt.subplots(figsize=(T["width"], 9.0))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9.0)
    ax.axis("off")
    x0, cw, ch, gap, rg = 2.9, 4.5, 2.1, 1.1, 0.35
    xr = x0 + cw + gap
    for x, head, sub, col in [(x0, "uniform", "direction rotated", OP_COLOR["insertion"]),
                              (xr, "rate-proportional", "direction kept", KEPT)]:
        ax.text(x + cw / 2, 8.7, head, ha="center", va="center", fontsize=T["fs"],
                fontweight="bold", color=col)
        ax.text(x + cw / 2, 8.25, sub, ha="center", va="center", fontsize=T["small"], color=MUTED)
    ys = [7.8 - ch - k * (ch + rg) for k in range(3)]
    labels = [("delete\nhalf", "count $-50\\%$"), ("add\n50%", "count $+50\\%$"),
              ("move\n50%", "count same")]
    for y, (name, count), col in zip(ys, labels, [COL["deletion"], INK, INK]):
        ax.text(x0 - 0.3, y + ch / 2 + 0.2, name, ha="right", va="center", fontsize=T["fs"],
                fontweight="bold", color=col, linespacing=0.95)
        ax.text(x0 - 0.3, y + 0.25, count, ha="right", va="center", fontsize=T["small"] - 6,
                color=MUTED)
    _tile(ax, s, x0, ys[0], 2 * cw + gap, ch, "deletion",
          note="random loss already keeps each neuron's share")
    for y, uni, prop in [(ys[1], "insertion", "ins_proportional"),
                         (ys[2], "swap_uniform", "swap_proportional")]:
        _tile(ax, s, x0, y, cw, ch, uni)
        _tile(ax, s, xr, y, cw, ch, prop)
        _arrow(ax, x0 + cw - 0.15, xr + 0.15, y + ch / 2)
    ax.text(x0 + cw + gap / 2, 0.2, f"same number of edited spikes in every tile   $\\cdot$   "
            f"clean {100 * CLEAN:.0f}%", ha="center", va="center", fontsize=T["small"] - 4,
            color=MUTED)
    save(fig, "p_mech_B2")


# ---------------------------------------------------------------- B3: tiles, one column per count
def mech_b3(s: dict) -> None:
    fig, ax = plt.subplots(figsize=(T["width"], 7.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    x0, cw, ch, cg, rg = 3.0, 3.4, 2.5, 0.25, 0.35
    cols = [("delete half", "count $-50\\%$", COL["deletion"]),
            ("add 50%", "count $+50\\%$", INK), ("move 50%", "count same", INK)]
    yt, yb = 6.7 - ch, 6.7 - 2 * ch - rg
    for k, (head, sub, col) in enumerate(cols):
        x = x0 + k * (cw + cg)
        ax.text(x + cw / 2, 7.45, head, ha="center", va="center", fontsize=T["fs"],
                fontweight="bold", color=col)
        ax.text(x + cw / 2, 7.02, sub, ha="center", va="center", fontsize=T["small"] - 4,
                color=MUTED)
    for y, head, sub, col in [(yt, "uniform", "direction\nrotated", OP_COLOR["insertion"]),
                              (yb, "rate-\nproportional", "direction\nkept", KEPT)]:
        ax.text(x0 - 0.25, y + ch / 2 + 0.45, head, ha="right", va="center", fontsize=T["fs"],
                fontweight="bold", color=col, linespacing=0.9)
        ax.text(x0 - 0.25, y + ch / 2 - 0.75, sub, ha="right", va="center",
                fontsize=T["small"] - 4, color=MUTED, linespacing=0.9)
    _tile(ax, s, x0, yb, cw, 2 * ch + rg, "deletion",
          note="random loss\nis already\nproportional", big=60)
    for k, (uni, prop) in enumerate([("insertion", "ins_proportional"),
                                     ("swap_uniform", "swap_proportional")], start=1):
        x = x0 + k * (cw + cg)
        _tile(ax, s, x, yt, cw, ch, uni, big=50)
        _tile(ax, s, x, yb, cw, ch, prop, big=50)
        ax.add_patch(FancyArrowPatch((x + cw / 2, yt + 0.12), (x + cw / 2, yb + ch - 0.12),
                                     arrowstyle="-|>,head_length=0.6,head_width=0.35",
                                     color=INK, lw=3, zorder=5, mutation_scale=30))
    ax.text(x0 + 1.5 * cw + cg, 0.35, f"same number of edited spikes in every tile   $\\cdot$   "
            f"clean {100 * CLEAN:.0f}%", ha="center", va="center", fontsize=T["small"] - 4,
            color=MUTED)
    save(fig, "p_mech_B3")


# ---------------------------------------------------------------- C: on the cosine curve
def mech_c(s: dict) -> None:
    fig, ax = plt.subplots(figsize=(T["width"], 7.0))
    cs = np.linspace(0.3, 0.999, 300)
    rel = norm.cdf((cs / np.sqrt(1 - cs**2) - X0) / W)
    ax.plot(cs, 100 * (CHANCE + rel * (CLEAN - CHANCE)), color=FAINT, lw=8, zorder=1,
            solid_capstyle="round")
    ax.axvspan(C_STAR, 1.0, color=KEPT, alpha=0.07, lw=0, zorder=0)
    ax.text(0.985, 4, "direction\nkept", ha="right", va="bottom", color=KEPT,
            fontsize=T["small"], fontweight="bold", linespacing=0.95)
    ax.text(0.31, 60, "direction\nrotated", ha="left", va="bottom", color=OP_COLOR["insertion"],
            fontsize=T["small"], fontweight="bold", linespacing=0.95)
    ref_lines(ax)
    lab = {"deletion": ("delete half", (-0.02, 0), "right"),
           "ins_proportional": ("add 50%,\nrate-prop.", (0.0, -7), "center"),
           "swap_proportional": ("move 50%,\nrate-prop.", (-0.02, 0), "right"),
           "insertion": ("add 50%,\nuniform", (0.02, 4), "left"),
           "swap_uniform": ("move 50%,\nuniform", (0.02, 5), "left")}
    for op, (txt, (dx, dy), ha) in lab.items():
        acc, cos = s[op]
        ax.plot(cos, acc, "o", ms=30, color=COL[op], zorder=3, mec="white", mew=3)
        ax.text(cos + dx, acc + dy, f"{txt}  {acc:.0f}%", ha=ha, va=("bottom" if dy > 0 else "top") if dy else "center",
                color=COL[op], fontsize=T["small"], fontweight="bold", linespacing=0.95)
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0, 80)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("cosine between clean and edited rates", fontsize=T["fs"])
    ax.set_ylabel("test accuracy (%)", fontsize=T["fs"])
    fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.17)
    save(fig, "p_mech_C")


# ---------------------------------------------------------------- D: rate profiles
def mech_d(s: dict) -> None:
    d = np.load(RES / "shd_matched_lif_mlp" / "asymmetry_analysis" / "arrays.npz")
    clean = d["clean_profile"].astype(float)
    order = np.argsort(clean)[::-1]
    xs = np.arange(len(clean))
    panels = [("deletion", "delete half"), ("ins_proportional", "add 50%, rate-prop."),
              ("insertion", "add 50%, uniform"), ("swap_uniform", "move 50%, uniform")]
    fig, axes = plt.subplots(2, 2, figsize=(T["width"], 8.0), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=0.55, wspace=0.08))
    ymax = clean.max() * 1.6
    for ax, (op, name) in zip(axes.flat, panels):
        prof = d[f"profile__{op}__all__0.5"].astype(float)
        prof = prof * clean.mean() / prof.mean()     # the readout ignores gain: compare shapes
        ax.fill_between(xs, clean[order], step="mid", color="#D3D1C7", lw=0)
        ax.step(xs, prof[order], where="mid", color=COL[op], lw=3.5)
        acc, cos = s[op]
        kept = cos > C_STAR
        ax.set_title(f"{name}:  {acc:.0f}%", loc="left", color=COL[op], fontweight="bold",
                     fontsize=T["small"], pad=10)
        ax.text(0.97, 0.9, "shape kept" if kept else "flattened", transform=ax.transAxes,
                ha="right", va="top", fontsize=T["small"] - 2,
                color=KEPT if kept else OP_COLOR["insertion"], fontweight="bold")
        ax.set_xlim(0, len(clean) - 1)
        ax.set_ylim(0, ymax)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1, 0].set_xlabel("neurons, sorted by clean rate", fontsize=T["small"])
    axes[1, 1].set_xlabel("grey: clean; each edit scaled to the clean mean", fontsize=T["small"] - 4,
                          color=MUTED)
    axes[0, 0].set_ylabel("rate", fontsize=T["small"])
    axes[1, 0].set_ylabel("rate", fontsize=T["small"])
    fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.1)
    save(fig, "p_mech_D")


def contact_sheet(names=("p_mech_A", "p_mech_B", "p_mech_C", "p_mech_D"),
                  out="mechanism_variants.png", shape=(2, 2), size=(16, 9.5)) -> None:
    import matplotlib.image as mpimg
    fig, axes = plt.subplots(*shape, figsize=size)
    for ax, n in zip(axes.flat, names):
        ax.imshow(mpimg.imread(PREVIEW / f"{n}.png"))
        ax.set_title(n.replace("p_mech_", "Design "), fontsize=16, loc="left")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(PREVIEW / out, dpi=90, facecolor="white")
    plt.close(fig)


def main() -> None:
    global PREVIEW
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path, default=None)
    args = ap.parse_args()
    PREVIEW = args.preview
    mpf.setup(dict(mpf.TARGETS["poster"], **T))
    s = stats()
    for f in (mech_a, mech_b, mech_c, mech_d, mech_a2, mech_b2, mech_b3):
        f(s)
    if PREVIEW is not None:
        contact_sheet()
        contact_sheet(("p_mech_A2", "p_mech_B2", "p_mech_B3"), "mechanism_variants_v2.png",
                      (1, 3), (24, 6.5))


if __name__ == "__main__":
    main()
