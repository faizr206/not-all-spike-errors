"""Summary figure: threshold slack measured UNDER the edits.

Reads results/slack_under_edits/all_experiments.csv (written by
analyze_slack_under_edits.py) and produces
report/image/sum_slack_under_edits.png:

  (a) last-hidden-layer fire-median ratio (edited / clean) at p = 0.5:
      deletion's surviving volleys keep most of their headroom (survivor
      selection) even though the layer's output rate collapses;
  (b) last-hidden-layer near-threshold (marginal) fire fraction, edited /
      clean: proportional insertion roughly doubles it (mistimed volleys
      converted by the LIF into near-threshold firing);
  (c) the decoupling phase diagram: output rate ratio vs fire-median ratio.
      Deletion moves left (rate collapse) while staying high on y; insertion
      moves right at depressed y - the two edits travel opposite edges.

All panels use the LAST spiking layer (stage-0 dynamics see raw data in the
stage-output edit convention, so stage 0 carries no edit signal).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
IMG = f"{ROOT}/report/image"

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

LABELS = [
    ("shd_matched_lif_mlp", "SHD"),
    ("shd_matched_lif_mlp_leak", "SHD-leak"),
    ("shd_matched_brf_mlp", "SHD-BRF"),
    ("har_matched_lif_mlp", "HAR"),
    ("gasdrift_matched_lif_mlp", "gas drift"),
    ("mitbih_matched_lif_mlp", "MIT-BIH"),
    ("hydraulic_accum_matched_lif_mlp", "hydr. accum."),
    ("hydraulic_cooler_matched_lif_mlp", "hydr. cooler"),
    ("hydraulic_leak_matched_lif_mlp", "hydr. leak"),
    ("hydraulic_stable_matched_lif_mlp", "hydr. stable"),
    ("hydraulic_valve_matched_lif_mlp", "hydr. valve"),
]
OP_COLORS = {"deletion": "tab:blue", "ins_proportional": "tab:red"}
OP_LABELS = {"deletion": "deletion", "ins_proportional": "prop. insertion"}


def last_layer(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the numerically-last hidden layer per experiment."""
    df = df.copy()
    df["layer_idx"] = df["layer"].str.replace("hidden", "").astype(int)
    return df[df["layer_idx"] == df.groupby("experiment")["layer_idx"].transform("max")]


def mean_repeats(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.groupby(["experiment", "op", "level"], as_index=False)[cols].mean()


def main() -> None:
    df = pd.read_csv(f"{ROOT}/results/slack_under_edits/all_experiments.csv")
    df = df[df["experiment"] != "smoke_har_lif"]
    last = last_layer(df)
    clean = (
        last[last["op"] == "clean"]
        .set_index("experiment")[["fire_median", "marginal_frac"]]
        .rename(columns={"fire_median": "clean_med", "marginal_frac": "clean_marg"})
    )
    edits = mean_repeats(last[last["op"] != "clean"], ["fire_median", "marginal_frac", "rate_ratio"])
    edits = edits.join(clean, on="experiment")
    edits["med_ratio"] = edits["fire_median"] / edits["clean_med"]
    edits["marg_ratio"] = edits["marginal_frac"] / edits["clean_marg"]
    p5 = edits[np.isclose(edits["level"], 0.5)]

    exps = [e for e, _ in LABELS if e in set(p5["experiment"])]
    names = [n for e, n in LABELS if e in set(p5["experiment"])]
    x = np.arange(len(exps))
    width = 0.38

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # (a) fire-median ratio at p=0.5
    ax = axes[0]
    for k, op in enumerate(OP_COLORS):
        vals = [
            p5[(p5["experiment"] == e) & (p5["op"] == op)]["med_ratio"].mean()
            for e in exps
        ]
        ax.bar(x + (k - 0.5) * width, vals, width, color=OP_COLORS[op], label=OP_LABELS[op])
    ax.axhline(1.0, color="0.3", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("last-layer fire-median ratio (edited / clean)")
    ax.set_title("(a) surviving volleys keep their headroom:\nfire median at p=0.5", fontsize=10)
    ax.legend(fontsize=8)

    # (b) marginal-fire fraction ratio at p=0.5
    ax = axes[1]
    for k, op in enumerate(OP_COLORS):
        vals = [
            p5[(p5["experiment"] == e) & (p5["op"] == op)]["marg_ratio"].mean()
            for e in exps
        ]
        ax.bar(x + (k - 0.5) * width, vals, width, color=OP_COLORS[op], label=OP_LABELS[op])
    ax.axhline(1.0, color="0.3", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("last-layer marginal-fire fraction (edited / clean)")
    ax.set_title("(b) near-threshold fires at p=0.5:\ninsertion pushes firing toward $\\theta$", fontsize=10)
    ax.legend(fontsize=8)

    # (c) decoupling phase diagram (both levels, all experiments)
    ax = axes[2]
    for op in OP_COLORS:
        sub = edits[edits["op"] == op]
        ax.scatter(sub["rate_ratio"], sub["med_ratio"], s=34, alpha=0.75,
                   color=OP_COLORS[op], label=OP_LABELS[op])
    ax.axhline(1.0, color="0.3", ls="--", lw=1)
    ax.axvline(1.0, color="0.3", ls="--", lw=1)
    ax.set_xlabel("last-layer output rate (edited / clean)")
    ax.set_ylabel("last-layer fire-median (edited / clean)")
    ax.set_title("(c) rate and headroom decouple:\nopposite edges of the phase diagram", fontsize=10)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = f"{IMG}/sum_slack_under_edits.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"wrote {out}")

    # console summary used for the report text
    for op in OP_COLORS:
        sub = p5[p5["op"] == op]
        print(
            f"{op:18s} p=0.5 last layer: med_ratio median={sub['med_ratio'].median():.3f} "
            f"[{sub['med_ratio'].min():.3f},{sub['med_ratio'].max():.3f}]  "
            f"marg_ratio median={sub['marg_ratio'].median():.3f} "
            f"[{sub['marg_ratio'].min():.3f},{sub['marg_ratio'].max():.3f}]  "
            f"rate_ratio median={sub['rate_ratio'].median():.3f}"
        )


if __name__ == "__main__":
    main()
