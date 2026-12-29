"""Summarize the paper-hardening batch (scripts/submit_hardening.sh).

1. Depth seed replicates: for SHD / HAR / hydraulic leak at depth 3 and 4,
   combine seed 42 (results/<fam>_matched_lif_mlp_w512_d<D>/) with seeds 43/44
   (..._seed43, ..._seed44) and report mean +- std of clean accuracy, the five
   operations at p=0.5, the deletion-insertion gap, and the proportional
   insertion cosine. Depth 2 uses the existing seed replicates
   (<fam>_matched_lif_mlp[_seed43|_seed44]/asymmetry_analysis).
2. Recurrent models: five-op table + cosines for shd_matched_lif / _brf.

Outputs: results/hardening_summary/{depth_seeds.csv,depth_seeds_agg.csv,
recurrent_ops.csv,REPORT.md}. Missing runs are reported, not fatal.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OPS = ["deletion", "ins_proportional", "insertion", "del_countmatched", "swap_uniform"]
FAMILIES = ["shd", "har", "hydraulic_leak"]
SEEDS = [42, 43, 44]


def read_battery(folder: Path) -> dict | None:
    summary = folder / "asymmetry_summary.csv"
    meta = folder / "asymmetry_meta.json"
    if not summary.exists() or not meta.exists():
        return None
    rows = list(csv.DictReader(summary.open()))
    out = {"clean": float(json.loads(meta.read_text())["clean_accuracy"]), "ops": {}}
    for row in rows:
        if row.get("scope", "all") != "all":
            continue
        key = (row["op"], round(float(row["level"]), 3))
        out["ops"][key] = {
            "acc": float(row["accuracy_mean"]),
            "cos": float(row["cosine_centered_mean"]),
        }
    return out


def run_folder(family: str, depth: int, seed: int) -> Path:
    base = f"{family}_matched_lif_mlp"
    if depth == 2:
        name = base if seed == 42 else f"{base}_seed{seed}"
        # depth-2 seed-42 runs exist under both protocols; prefer the sweep one.
        sub = "asymmetry_analysis_sweep" if seed == 42 else "asymmetry_analysis"
        folder = ROOT / "results" / name / sub
        if not folder.exists():
            folder = ROOT / "results" / name / "asymmetry_analysis"
        return folder
    name = f"{base}_w512_d{depth}" + ("" if seed == 42 else f"_seed{seed}")
    return ROOT / "results" / name / "asymmetry_analysis_sweep"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=float, default=0.5)
    parser.add_argument("--out-dir", default="results/hardening_summary")
    args = parser.parse_args()
    lvl = round(args.level, 3)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed, missing = [], []
    for fam in FAMILIES:
        for depth in (2, 3, 4):
            for seed in SEEDS:
                folder = run_folder(fam, depth, seed)
                bat = read_battery(folder)
                if bat is None:
                    missing.append(str(folder.relative_to(ROOT)))
                    continue
                row = {"family": fam, "depth": depth, "seed": seed, "clean": bat["clean"]}
                for op in OPS:
                    cell = bat["ops"].get((op, lvl))
                    row[f"{op}_acc"] = cell["acc"] if cell else np.nan
                    row[f"{op}_cos"] = cell["cos"] if cell else np.nan
                row["gap_del_ins"] = row["deletion_acc"] - row["insertion_acc"]
                row["gap_del_prop"] = row["deletion_acc"] - row["ins_proportional_acc"]
                per_seed.append(row)

    fields = list(per_seed[0].keys()) if per_seed else []
    with (out_dir / "depth_seeds.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_seed)

    metrics = ["clean", "deletion_acc", "insertion_acc", "ins_proportional_acc",
               "gap_del_ins", "gap_del_prop", "ins_proportional_cos", "deletion_cos"]
    agg = []
    for fam in FAMILIES:
        for depth in (2, 3, 4):
            rows = [r for r in per_seed if r["family"] == fam and r["depth"] == depth]
            if not rows:
                continue
            entry = {"family": fam, "depth": depth, "n_seeds": len(rows)}
            for m in metrics:
                vals = np.array([r[m] for r in rows], dtype=float)
                entry[f"{m}_mean"] = float(np.nanmean(vals))
                entry[f"{m}_std"] = float(np.nanstd(vals, ddof=1)) if len(rows) > 1 else np.nan
            agg.append(entry)
    if agg:
        with (out_dir / "depth_seeds_agg.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(agg[0].keys()))
            writer.writeheader()
            writer.writerows(agg)

    rec_rows = []
    for exp in ("shd_matched_lif", "shd_matched_brf"):
        bat = read_battery(ROOT / "results" / exp / "asymmetry_analysis")
        if bat is None:
            missing.append(f"results/{exp}/asymmetry_analysis")
            continue
        levels = sorted({lv for (_, lv) in bat["ops"]})
        for lv in levels:
            row = {"model": exp, "clean": bat["clean"], "level": lv}
            for op in OPS:
                cell = bat["ops"].get((op, lv))
                row[f"{op}_acc"] = cell["acc"] if cell else np.nan
                row[f"{op}_cos"] = cell["cos"] if cell else np.nan
            rec_rows.append(row)
    if rec_rows:
        with (out_dir / "recurrent_ops.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rec_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rec_rows)

    def pm(e: dict, m: str, scale: float = 100.0, nd: int = 1) -> str:
        mean, std = e[f"{m}_mean"] * scale, e[f"{m}_std"] * scale
        return f"{mean:.{nd}f}" if np.isnan(std) else f"{mean:.{nd}f} ± {std:.{nd}f}"

    lines = ["# Paper-hardening summary", "",
             f"## Depth seed replicates (p = {args.level}, accuracy in %)", "",
             "| Family | Depth | Seeds | Clean | Deletion | Prop. ins. | Uniform ins. | Gap del−ins | Gap del−prop | Prop. cos |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in agg:
        lines.append(
            f"| {e['family']} | {e['depth']} | {e['n_seeds']} | {pm(e, 'clean')} | {pm(e, 'deletion_acc')} | "
            f"{pm(e, 'ins_proportional_acc')} | {pm(e, 'insertion_acc')} | {pm(e, 'gap_del_ins')} | "
            f"{pm(e, 'gap_del_prop')} | {pm(e, 'ins_proportional_cos', 1.0, 2)} |")
    lines += ["", "## Recurrent SHD models (accuracy in %, centered cosine in brackets)", "",
              "| Model | Clean | p | Deletion | Prop. ins. | Uniform ins. | Count-m. del. | Swap |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rec_rows:
        cells = " | ".join(f"{100 * r[f'{op}_acc']:.1f} [{r[f'{op}_cos']:.2f}]" for op in OPS)
        lines.append(f"| {r['model']} | {100 * r['clean']:.1f} | {r['level']} | {cells} |")
    if missing:
        lines += ["", "## Missing (not yet run or failed)", ""] + [f"- `{m}`" for m in missing]
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
