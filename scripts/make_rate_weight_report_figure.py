#!/usr/bin/env python
"""Report figure: firing rate vs. connecting weight for the SHD LIF and BRF MLPs.

Three panels summarizing the rate-weight analysis of
results/rate_weight_relation_summary/ (Section~\ref{sec:rateweight} of the
summary report), restricted to the two in-scope neuron families:

(a) SHD LIF MLP, hidden0: per-neuron firing rate vs. mean incoming weight.
(b) SHD BRF MLP, hidden0: same.
(c) Mean incoming weight per firing-rate decile for both neurons.

Writes the figure into the report image directory and next to the analysis
outputs.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("arwr", ROOT / "scripts" / "analyze_rate_weight_relation.py")
arwr = importlib.util.module_from_spec(spec)
sys.modules["arwr"] = arwr
spec.loader.exec_module(arwr)

from src.config import load_config


def neuron_arrays(experiment: str, device: torch.device, max_samples: int, num_workers: int):
    cfg = load_config(ROOT / "config" / f"{experiment}.yaml")
    cfg["dataset"]["loader"]["num_workers"] = num_workers
    if max_samples > 0:
        cfg["dataset"]["test_subset"] = max_samples
    model, loaders = arwr.load_model_and_loaders(cfg, ROOT / "results", experiment, device)
    stages = arwr.model_stages(model)
    rates = arwr.per_neuron_rates(model, stages, loaders.test, device)
    head = arwr.head_weight(model)
    out = {}
    for idx, stage in enumerate(stages):
        next_stage = stages[idx + 1] if idx + 1 < len(stages) else None
        rate = rates[stage.name].numpy().astype(np.float64)
        incoming = arwr.weight_stats(arwr.incoming_matrix(stage), axis=1)["mean"]
        axis = arwr.outgoing_axis(stage, next_stage)
        outgoing = arwr.weight_stats(arwr.outgoing_matrix(stage, next_stage, head), axis=axis)["mean"]
        out[stage.name] = {"rate": rate, "incoming": incoming, "outgoing": outgoing}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-bins", type=int, default=10)
    parser.add_argument("--output-name", default="sum_rate_weight_lif_brf.png")
    args = parser.parse_args()
    device = torch.device(args.device)

    lif = neuron_arrays("shd_matched_lif_mlp", device, args.max_samples, args.num_workers)
    brf = neuron_arrays("shd_matched_brf_mlp", device, args.max_samples, args.num_workers)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for ax, data, name in [(axes[0], lif, "LIF"), (axes[1], brf, "BRF")]:
        rate = data["hidden0"]["rate"]
        weight = data["hidden0"]["incoming"]
        ax.scatter(rate, weight, s=9, alpha=0.45, color="tab:blue" if name == "LIF" else "tab:red")
        coefficients = np.polyfit(rate, weight, 1)
        grid = np.linspace(rate.min(), rate.max(), 64)
        ax.plot(grid, np.polyval(coefficients, grid), color="black", linewidth=1.4)
        r = float(np.corrcoef(rate, weight)[0, 1])
        ax.axhline(0.0, color="grey", linewidth=0.8, alpha=0.7)
        ax.set_title(f"SHD {name} MLP, hidden0 incoming (r = {r:+.2f})", fontsize=10)
        ax.set_xlabel("firing rate (spikes / timestep)")
        ax.set_ylabel("mean incoming weight")
    ax = axes[2]
    for data, name, color in [(lif, "LIF", "tab:blue"), (brf, "BRF", "tab:red")]:
        rate = data["hidden0"]["rate"]
        weight = data["hidden0"]["incoming"]
        order = np.argsort(rate, kind="stable")
        bins = np.array_split(order, args.num_bins)
        x = np.arange(1, args.num_bins + 1)
        y = np.array([weight[idx].mean() for idx in bins])
        err = np.array([weight[idx].std() / np.sqrt(idx.size) for idx in bins])
        ax.errorbar(x, y, yerr=err, marker="o", capsize=2, color=color, label=name)
    ax.axhline(0.0, color="grey", linewidth=0.8, alpha=0.7)
    ax.set_title("Mean incoming weight per rate decile (hidden0)", fontsize=10)
    ax.set_xlabel("firing-rate decile (low -> high)")
    ax.set_ylabel("mean weight in decile")
    ax.set_xticks(list(range(1, args.num_bins + 1)))
    ax.legend(fontsize=9)
    fig.tight_layout()

    out_paths = [
        ROOT / "results" / "rate_weight_relation_summary" / args.output_name,
        ROOT / "report" / "image" / args.output_name,
    ]
    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches="tight")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
