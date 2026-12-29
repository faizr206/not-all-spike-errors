#!/usr/bin/env python
"""Class-signal fraction of the readout rate vector, per model.

eta = S_B / S_T on centered time-averaged last-hidden rates:
how much of the per-sample centered rate vector's variance is between-class
(class signal) vs within-class (class-irrelevant structure).  A pure class
code has eta -> 1; a code dominated by irrelevant variability has small eta,
and edit noise mostly misses the readout's decision axes.

Outputs -> stdout table (also appended as rate_class_signal.csv in --output-dir).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


acs = _load_module("acs", ROOT / "scripts" / "analyze_code_structure.py")
aea = acs.aea

from src.config import load_config
from src.data import make_loaders
from src.models import build_model


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=12000)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.models.split(","):
        exp, depth, width, spec_config = acs.parse_model_spec(spec.strip())
        cfg = load_config(spec_config or args.config)
        if width:
            cfg.setdefault("model", {})["hidden_layers"] = [width] * depth
        cfg["dataset"]["loader"]["num_workers"] = args.num_workers
        cfg["dataset"]["loader"]["eval_batch_size"] = args.eval_batch_size
        if args.max_samples > 0:
            cfg["dataset"]["test_subset"] = args.max_samples
        loaders = make_loaders(cfg)
        model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
        state = torch.load(Path(args.results_root) / exp / "checkpoint_best.pt",
                           map_location=device, weights_only=False)
        model.load_state_dict(state.get("model", state.get("model_state_dict")))
        model.eval().to(device)
        model._hidden_edit = {}
        model._global_edit = None
        stages = [name for name, _ in aea.spiking_stages(model)]
        last = stages[-1]
        rbars, ys = [], []
        with torch.no_grad():
            for x, y in loaders.test:
                out = acs.forward_logits(model, x.to(device), stages)
                rbars.append(out["rates"][last].float().mean(dim=0).cpu())
                ys.append(y)
        rbar = torch.cat(rbars)
        y = torch.cat(ys)
        rc = rbar - rbar.mean(dim=1, keepdim=True)  # centered per sample (law's space)
        mu = rc.mean(dim=0)
        s_t = float(((rc - mu) ** 2).sum())
        s_b = 0.0
        for k in torch.unique(y):
            m = y == k
            s_b += float(m.sum()) * float(((rc[m].mean(dim=0) - mu) ** 2).sum())
        # spike density of last hidden layer (mean spikes per neuron per timestep)
        dens = float((rbar > 0).float().mean())
        row = {"experiment": exp, "eta_between_over_total": s_b / max(s_t, 1e-12),
               "rate_mean": float(rbar.mean()), "rate_nonzero_fraction": dens,
               "n": int(y.numel())}
        rows.append(row)
        print(f"[{exp}] eta(S_B/S_T) = {row['eta_between_over_total']:.4f}  "
              f"mean rate {row['rate_mean']:.4f}  nonzero {dens:.3f}", flush=True)
    with (out_dir / "rate_class_signal.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
