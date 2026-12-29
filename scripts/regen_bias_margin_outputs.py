#!/usr/bin/env python
"""Regenerate figure + REPORT.md for the bias-margin boundary from saved CSVs.

The sweep itself is unchanged; this only re-renders outputs after edits to the
figure/report code (Part A census is re-measured because the figure needs the
raw margin tensors - it costs a few seconds).
"""

from __future__ import annotations

import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import load_config
from src.data import make_loaders
from src.models import build_model

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "aea", ROOT / "scripts" / "analyze_edit_asymmetry.py"
)
aea = importlib.util.module_from_spec(_spec)
sys.modules["aea"] = aea
_spec.loader.exec_module(aea)

import analyze_bias_margin_boundary as bmb

OUT_DIR = ROOT / "results" / "shd_matched_lif_mlp" / "bias_margin_boundary"


def main() -> None:
    cfg = load_config("config/shd_matched_lif_mlp.yaml")
    cfg["dataset"]["loader"]["num_workers"] = 4
    loaders = make_loaders(cfg)
    device = torch.device("cpu")
    census = {}
    for exp, width, depth, d in bmb.MODELS:
        mc = copy.deepcopy(cfg)
        if width:
            mc.setdefault("model", {})["hidden_layers"] = [width] * depth
        model = build_model(mc.get("model", {}), loaders.input_channels, loaders.num_classes)
        state = torch.load(ROOT / "results" / exp / "checkpoint_best.pt",
                           map_location=device, weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))
        model.eval().to(device)
        W, b = aea.head_parameters(model)
        b = b.detach().clone().float()
        stages = [n for n, _ in aea.spiking_stages(model)]
        last = stages[-1]
        z, rbar, y = bmb.collect_logits(model, loaders, device, stages, last)
        ms = bmb.margin_stats(z, y)
        census[exp] = dict(model=model, W=W, b=b, z=z, y=y, a_i=None,
                           acc=float((z.argmax(1) == y).float().mean()),
                           margin_stats=ms, depth=d, stages=stages, last=last)
        print("census", exp, "ok", flush=True)

    def load_rows(path, float_fields, int_fields=()):
        rows = []
        for r in csv.DictReader(open(path)):
            row = {}
            for k, v in r.items():
                if k in float_fields:
                    row[k] = float(v) if v not in ("", "nan") else float("nan")
                elif k in int_fields:
                    row[k] = int(float(v))
                else:
                    row[k] = v
            rows.append(row)
        return rows

    ff = ["spread", "clean_acc_at_bias", "accuracy", "rel_accuracy", "cosine",
          "slope", "flip_rate", "bias_adv_flip_frac"]
    sweep_rows = load_rows(OUT_DIR / "bias_sweep.csv", ff, ("repeat",))
    pred_rows = load_rows(OUT_DIR / "prediction_validation.csv", ("measured", "predicted"))

    sigma_b = float(census[bmb.CAUSAL_MODEL]["b"].std())
    bmb.make_figure(OUT_DIR, census, sweep_rows, pred_rows, sigma_b)
    census_rows = list(csv.DictReader(open(OUT_DIR / "bias_margin_census.csv")))
    for r in census_rows:
        for k in list(r):
            if k != "experiment":
                try:
                    r[k] = float(r[k])
                except ValueError:
                    pass
    bmb.write_report(OUT_DIR, census_rows, sweep_rows, pred_rows, sigma_b)
    print("regenerated", OUT_DIR)


if __name__ == "__main__":
    main()
