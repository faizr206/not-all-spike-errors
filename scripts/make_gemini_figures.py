"""Figures drawn specifically for the Gemini A0 poster (poster_gemini/poster.tex).

Sized to one Gemini column (0.3 x 1189 mm minus block padding, ~340 mm) so LaTeX
includes them at about 100% and labels print at ~24-26 pt, matching the body text.

Output: report/image/{poster_gemini,paper}/fig_edit_strips.pdf
(the paper copy is the same design at \textwidth with 8-10 pt labels)

  fig_edit_strips   the five matched-budget operations as stacked raster strips,
                    with SHD accuracy at the same budget on the right
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_poster_figures import IMG, OP_COLOR, RES, read_csv, toy_edit  # noqa: E402

MM = 1 / 25.4
INK = "#1A1A1A"
MUTED = "#6B6A65"
PALE = "#B5D4F4"
P = 0.5
CLEAN_ACC = 0.6992049469964664  # results/shd_matched_lif_mlp/asymmetry_analysis/asymmetry_meta.json

ROWS = [  # (op key, label, colour of inserted spikes)
    ("clean", "clean", None),
    ("deletion", "deletion", None),
    ("ins_proportional", "rate-prop. insertion", OP_COLOR["ins_proportional"]),
    ("del_countmatched", "count-matched deletion", None),
    ("insertion", "uniform insertion", OP_COLOR["insertion"]),
    ("swap_uniform", "swap", OP_COLOR["insertion"]),
]


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "font.size": 26,
        "pdf.fonttype": 42,
        "savefig.transparent": True,
    })


def shd_accuracy_at(p: float) -> dict[str, float]:
    folder = RES / "shd_matched_lif_mlp" / "asymmetry_analysis"
    rows = read_csv(folder / "asymmetry_summary.csv")
    acc = {r["op"]: float(r["accuracy_mean"]) for r in rows
           if r["scope"] == "all" and abs(float(r["level"]) - p) < 1e-9}
    acc["clean"] = CLEAN_ACC
    return acc


# per-target geometry and type sizes (pt): poster = one Gemini column, paper = \textwidth
TARGETS = {
    "poster_gemini": dict(width_mm=340, row_mm=38, head_mm=16, fs_head=22, fs_label=26,
                          fs_acc=28, rule=1.5),
    "paper": dict(width_mm=160, row_mm=10.5, head_mm=6, fs_head=8, fs_label=9.5,
                  fs_acc=10, rule=0.5),
}


def fig_edit_strips(target: str) -> None:
    g = TARGETS[target]
    width_mm, row_mm, head_mm = g["width_mm"], g["row_mm"], g["head_mm"]
    rng = np.random.default_rng(4)
    n_neu, T = 6, 44
    rates = np.array([0.55, 0.42, 0.3, 0.18, 0.09, 0.04])
    S = rng.random((n_neu, T)) < rates[:, None]
    acc = shd_accuracy_at(P)

    height_mm = head_mm + row_mm * len(ROWS)
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    # columns (fractions of width): label | raster | accuracy
    x_lab, x_r0, x_r1, x_acc = 0.0, 0.385, 0.85, 1.0
    top = 1 - head_mm / height_mm
    row_h = (row_mm / height_mm)

    fig.text(x_lab, 1 - 0.3 * head_mm / height_mm, "operation", color=MUTED, fontsize=g["fs_head"],
             va="top")
    fig.text((x_r0 + x_r1) / 2, 1 - 0.3 * head_mm / height_mm,
             f"toy raster, $p$ = {P}  (time →)", color=MUTED, fontsize=g["fs_head"], va="top",
             ha="center")
    fig.text(x_acc, 1 - 0.3 * head_mm / height_mm, f"SHD acc.", color=MUTED, fontsize=g["fs_head"],
             va="top", ha="right")

    for k, (op, label, ins_color) in enumerate(ROWS):
        y0 = top - (k + 1) * row_h
        color = INK if op == "clean" else OP_COLOR[op]
        if k > 0:
            fig.add_artist(plt.Line2D([0, 1], [y0 + row_h, y0 + row_h], color="#E4E2DA", lw=g["rule"],
                                      transform=fig.transFigure))
        fig.text(x_lab, y0 + row_h / 2, label, color=color, fontsize=g["fs_label"], fontweight="bold",
                 va="center")
        fig.text(x_acc, y0 + row_h / 2, f"{100 * acc[op]:.1f}%", color=color, fontsize=g["fs_acc"],
                 fontweight="bold", va="center", ha="right")

        ax = fig.add_axes([x_r0, y0 + 0.12 * row_h, x_r1 - x_r0, 0.76 * row_h])
        ax.axis("off")
        if op == "clean":
            kept, deleted, inserted = S, np.zeros_like(S), np.zeros_like(S)
        else:
            kept, deleted, inserted = toy_edit(S, op, P, np.random.default_rng(10 + k))
        tick_h = (0.76 * row_mm * MM * 72) / n_neu * 0.85
        tick_w = ((x_r1 - x_r0) * width_mm * MM * 72) / T * 0.55
        for mask, col in ((kept, INK), (deleted, PALE), (inserted, ins_color)):
            if col is None or not mask.any():
                continue
            yy, xx = np.nonzero(mask)
            ax.plot(xx, yy, "|", color=col, ms=tick_h, mew=tick_w)
        ax.set_xlim(-0.8, T - 0.2)
        ax.set_ylim(n_neu - 0.5, -0.5)

    out = IMG / target
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_edit_strips.pdf")
    plt.close(fig)
    print(f"  {target}/fig_edit_strips.pdf")


def main() -> None:
    setup()
    for target in sys.argv[1:] or TARGETS:
        fig_edit_strips(target)


if __name__ == "__main__":
    main()
