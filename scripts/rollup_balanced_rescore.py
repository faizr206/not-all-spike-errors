#!/usr/bin/env python3
"""Roll up the balanced-accuracy re-scoring of the imbalanced-family probes.

Reads the four ``op_dose_per_class.csv`` files produced by
``scripts/analyze_code_structure.py`` under ``results/balanced_rescore/`` and
the probe logs (for the clean reference line ``[exp] clean acc A balanced B``,
which the CSVs do not store) and produces
``results/balanced_rescore/balanced_vs_overall.csv`` with one row per
(model, depth, op, level):

  overall accuracy (edited), balanced accuracy (edited), flip rate,
  clean overall / balanced accuracy, gap columns (edited - clean), and the
  deletion-vs-insertion balanced-accuracy gap at that (model, level).

Usage:
  python3 scripts/rollup_balanced_rescore.py \
      [--root results/balanced_rescore] [--log-dir DIR] [--out CSV]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

FAMILIES = ["mitbih_unweighted", "mitbih_balanced", "valve_unweighted", "valve_balanced"]
CLEAN_RE = re.compile(
    r"^\[(?P<exp>[^\]]+)\] clean acc (?P<clean_overall>[0-9.]+) "
    r"balanced (?P<clean_balanced>[0-9.]+)"
)


def parse_clean_stats(log_dir: Path) -> pd.DataFrame:
    """Extract `[exp] clean acc A balanced B` lines from every *.log in log_dir."""
    rows = []
    for log in sorted(log_dir.glob("*.log")):
        for line in log.read_text(errors="replace").splitlines():
            m = CLEAN_RE.match(line.strip())
            if m:
                rows.append(
                    {
                        "experiment": m.group("exp"),
                        "clean_overall_accuracy": float(m.group("clean_overall")),
                        "clean_balanced_accuracy": float(m.group("clean_balanced")),
                    }
                )
    if not rows:
        raise SystemExit(f"no '[exp] clean acc ... balanced ...' lines found in {log_dir}")
    return pd.DataFrame(rows).drop_duplicates(subset="experiment", keep="last")


def depth_from_meta(probe_dir: Path) -> dict[str, int]:
    """experiment -> depth, from probe_meta.json's 'models' spec (exp@depth@width)."""
    meta = probe_dir / "probe_meta.json"
    if not meta.exists():
        return {}
    import json

    specs = json.loads(meta.read_text()).get("models", "")
    out = {}
    for spec in specs.split(","):
        spec = spec.strip()
        if not spec:
            continue
        parts = spec.split("@")
        out[parts[0]] = int(parts[1]) if len(parts) > 1 and parts[1] else 2
    return out


def load_family(root: Path, family: str, clean: pd.DataFrame) -> pd.DataFrame:
    probe_dir = root / family
    dose = pd.read_csv(probe_dir / "op_dose_per_class.csv")
    depths = depth_from_meta(probe_dir)
    dose["family"] = family
    dose["dataset"] = "mitbih" if family.startswith("mitbih") else "valve"
    dose["weighting"] = "balanced" if family.endswith("_balanced") else "unweighted"
    dose["depth"] = dose["experiment"].map(depths).fillna(2).astype(int)
    dose = dose.merge(clean, on="experiment", how="left")
    missing = dose[dose["clean_balanced_accuracy"].isna()]["experiment"].unique()
    if len(missing):
        print(f"WARNING [{family}]: no clean stats for {list(missing)}")
    return dose


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="results/balanced_rescore")
    ap.add_argument("--log-dir", default=None,
                    help="dir with probe logs (default: <root>/logs)")
    ap.add_argument("--out", default=None, help="output csv (default: <root>/balanced_vs_overall.csv)")
    args = ap.parse_args()

    root = Path(args.root)
    log_dir = Path(args.log_dir) if args.log_dir else None
    if log_dir is None:
        for cand in (root / "logs",):
            if cand.is_dir() and list(cand.glob("*.log")):
                log_dir = cand
                break
    if log_dir is None:
        raise SystemExit("no probe log directory found; pass --log-dir")
    clean = parse_clean_stats(log_dir)

    frames = [load_family(root, fam, clean) for fam in FAMILIES]
    df = pd.concat(frames, ignore_index=True)

    # gap columns (edited - clean)
    df["overall_acc_gap"] = df["accuracy_mean"] - df["clean_overall_accuracy"]
    df["balanced_acc_gap"] = df["balanced_accuracy_mean"] - df["clean_balanced_accuracy"]

    # deletion-vs-insertion balanced gap per (experiment, level)
    pivot = df.pivot_table(index=["experiment", "level"], columns="op",
                           values="balanced_accuracy_mean")
    if {"deletion", "insertion"} <= set(pivot.columns):
        gap = (pivot["deletion"] - pivot["insertion"]).rename("del_minus_ins_balanced")
        overall_gap = (df.pivot_table(index=["experiment", "level"], columns="op",
                                      values="accuracy_mean")
                       .eval("deletion - insertion").rename("del_minus_ins_overall"))
        df = df.merge(gap.reset_index(), on=["experiment", "level"], how="left")
        df = df.merge(overall_gap.reset_index(), on=["experiment", "level"], how="left")

    df = df.sort_values(["family", "depth", "op", "level"]).reset_index(drop=True)
    out = Path(args.out) if args.out else root / "balanced_vs_overall.csv"
    cols = ["family", "dataset", "weighting", "experiment", "depth", "op", "level",
            "accuracy_mean", "accuracy_std", "balanced_accuracy_mean", "balanced_accuracy_std",
            "clean_overall_accuracy", "clean_balanced_accuracy",
            "overall_acc_gap", "balanced_acc_gap",
            "del_minus_ins_balanced", "del_minus_ins_overall", "flip_rate"]
    class_cols = [c for c in df.columns if c.startswith("class_") and c.endswith("_mean")]
    df[cols + sorted(class_cols)].round(6).to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")

    # ---- stdout summary -------------------------------------------------
    pd.set_option("display.width", 200)
    ops = ["deletion", "ins_proportional", "insertion", "del_countmatched", "swap_uniform"]
    for fam in FAMILIES:
        sub = df[df["family"] == fam]
        print(f"\n=== {fam} ===")
        for (_, exp, depth), g in sub.groupby(["dataset", "experiment", "depth"], sort=False):
            clean_o = g["clean_overall_accuracy"].iloc[0]
            clean_b = g["clean_balanced_accuracy"].iloc[0]
            print(f"\n{exp} (depth {depth}): clean overall {clean_o:.4f} | clean balanced {clean_b:.4f}")
            tbl = g.pivot_table(index="op", columns="level", values="balanced_accuracy_mean")
            tbl = tbl.reindex([o for o in ops if o in tbl.index])
            print("  balanced acc by level:")
            print((tbl.round(4).to_string()).replace("\n", "\n  "))
            for lvl in (0.3, 0.5):
                if lvl not in tbl.columns:
                    continue
                d = tbl.loc["deletion", lvl] if "deletion" in tbl.index else float("nan")
                i = tbl.loc["insertion", lvl] if "insertion" in tbl.index else float("nan")
                p = tbl.loc["ins_proportional", lvl] if "ins_proportional" in tbl.index else float("nan")
                verdict = "deletion > insertion" if d > i else ("insertion >= deletion" if i >= d else "?")
                print(f"  p={lvl:g}: deletion bacc {d:.4f} vs insertion bacc {i:.4f} "
                      f"(del-ins {d - i:+.4f}) -> {verdict}; ins_proportional bacc {p:.4f} "
                      f"(del-ins_prop {d - p:+.4f})")


if __name__ == "__main__":
    main()
