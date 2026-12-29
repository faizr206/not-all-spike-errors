#!/usr/bin/env python
"""Per-neuron firing rate vs. connecting-weight statistics across the result zoo.

Extends the original shd_matched_mlp analysis to every run in results/ with a
checkpoint: seed replicates, the SHD width x depth sweep, and the other
datasets (cifar10, cifar10dvs, dvs_gesture, ssc and the temporal_npz suites).
Supports both MLPSpikeNet and VGGSpikeNet.

For every spiking stage of every run:
  1. forward the test split through the model, accumulating per-neuron firing
     rates with forward hooks on the neuron modules;
  2. incoming weights of unit j = unit j's row of the stage weight (linear row
     or conv filter j flattened); outgoing weights = unit j's column/slice of
     the next stage's weight, or the readout column for the last stage;
  3. Pearson/Spearman correlation between per-unit rate and per-unit mean /
     mean-|.| incoming and outgoing weight, plus firing-rate decile profiles.

Outputs (default --output-dir results/rate_weight_relation_summary):
- correlations.csv        per run x layer x direction rate-weight correlations
- runs_summary.csv        per-run summary cells (in_first/in_mean/out_mean/out_last)
- seeds.csv               correlations aggregated across seed replicates
- rate_deciles.csv        mean weight per rate decile (per run + per dataset-family)
- neuron_rate_weight.csv  optional per-neuron raw values (--neuron-csv)
- summary.json, README.md
- dataset_family_heatmap.png, shd_width_depth_heatmap.png, seed_consistency.png

Runs are auto-discovered under --results-root when their name matches one of
the DEFAULT_INCLUDE patterns; configs for derived names (seed / geometric /
width-depth suffixes) are resolved by stripping suffixes down to an existing
config file, re-applying width/depth as model overrides.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, NamedTuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import make_loaders
from src.models import MLPSpikeNet, SeqConvBlock, VGGSpikeNet, build_model


DIRECTIONS = ("incoming", "outgoing")
SUMMARY_CELLS = ("in_first", "in_mean", "out_mean", "out_last")

DEFAULT_INCLUDE = (
    r"shd_matched_(qif|lif|rf|brf)_mlp(_seed\d+)?",
    r"shd_matched_(qif|lif|rf|brf)_mlp_geometric_ratio1(_seed\d+)?",
    r"shd_matched_lif_mlp_leak(_w\d+_d\d+)?",
    r"shd_matched_(qif|lif|rf|brf)_mlp_w\d+_d\d+",
    r"cifar10_(lif|qif|rf|brf)",
    r"cifar10_rf_freq\d+",
    r"cifar10dvs_(lif|qif|brf_original_style)",
    r"dvsgesture_matched_(lif|qif|rf|brf)(_t100)?",
    r"dvsgesture_matched_lif_mlp",
    r"(gasdrift|har|hydraulic_accum|hydraulic_cooler|hydraulic_leak|hydraulic_stable)_matched_lif_mlp"
    r"(_seed\d+|_w\d+_d\d+)?",
    r"hydraulic_valve_matched_lif_mlp(_balanced|_sqrtbal)?(_w\d+_d\d+)?",
    r"mitbih_matched_lif_mlp(_balanced|_sqrtbal)?(_w\d+_d\d+)?",
    r"ssc_matched_(lif|qif|rf|brf)_mlp",
)
DATASET_PATTERN = re.compile(
    r"^(shd|cifar10dvs|cifar10|dvsgesture|gasdrift|har|hydraulic_accum|hydraulic_cooler"
    r"|hydraulic_leak|hydraulic_stable|hydraulic_valve|mitbih|ssc)_"
)
FAMILY_PATTERN = re.compile(r"_(lif|qif|rf|brf)(?=_|$)")
SEED_PATTERN = re.compile(r"_seed(\d+)$")
WIDTH_DEPTH_PATTERN = re.compile(r"_w(\d+)_d(\d+)$")
GEOMETRIC_PATTERN = re.compile(r"_geometric_ratio[\d.]+$")


class Stage(NamedTuple):
    name: str
    neuron: torch.nn.Module
    weight: torch.Tensor
    kind: str  # "linear" | "conv"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        print(f"skip empty csv {path}")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def family_of(name: str) -> str:
    match = FAMILY_PATTERN.search(name)
    return match.group(1) if match else "unknown"


def dataset_of(name: str) -> str:
    match = DATASET_PATTERN.match(name)
    return match.group(1) if match else "unknown"


def resolve_experiment(name: str, config_dir: Path) -> tuple[dict[str, Any], Path]:
    """Map a result directory name to (overrides, config path)."""
    overrides: dict[str, Any] = {}
    current = name
    while True:
        candidate = config_dir / f"{current}.yaml"
        if candidate.is_file():
            return overrides, candidate
        match = WIDTH_DEPTH_PATTERN.search(current)
        if match:
            overrides["width"] = int(match.group(1))
            overrides["depth"] = int(match.group(2))
            current = current[: match.start()]
            continue
        match = SEED_PATTERN.search(current)
        if match:
            overrides["seed"] = int(match.group(1))
            current = current[: match.start()]
            continue
        match = GEOMETRIC_PATTERN.search(current)
        if match:
            current = current[: match.start()]
            continue
        raise FileNotFoundError(
            f"No config found for {name!r} (stripped down to {current!r}) under {config_dir}"
        )


def discover_runs(results_root: Path, include: tuple[str, ...]) -> list[str]:
    patterns = [re.compile(pattern) for pattern in include]
    runs = []
    for entry in sorted(results_root.iterdir()):
        if not (entry / "checkpoint_best.pt").is_file():
            continue
        if any(pattern.fullmatch(entry.name) for pattern in patterns):
            runs.append(entry.name)
    return runs


def model_stages(model: torch.nn.Module) -> list[Stage]:
    if isinstance(model, MLPSpikeNet):
        return [
            Stage(f"hidden{i}", block.neuron, block.linear.weight, "linear")
            for i, block in enumerate(model.layers)
        ]
    if isinstance(model, VGGSpikeNet):
        stages = []
        conv_idx = 0
        for layer in model.features:
            if isinstance(layer, SeqConvBlock):
                stages.append(Stage(f"conv{conv_idx}", layer.neuron, layer.conv.weight, "conv"))
                conv_idx += 1
        stages.append(Stage("classifier", model.classifier.neuron, model.classifier.linear.weight, "linear"))
        return stages
    raise ValueError(f"Unsupported model type: {type(model).__name__}")


def head_weight(model: torch.nn.Module) -> torch.Tensor:
    head = model.head
    weight = head.linear.weight if hasattr(head, "linear") else head.weight
    return weight.detach().float().cpu()


def incoming_matrix(stage: Stage) -> np.ndarray:
    w = stage.weight.detach().float().cpu()
    if stage.kind == "conv":
        w = w.flatten(1)
    return w.numpy().astype(np.float64)  # units on axis 0


def outgoing_matrix(stage: Stage, next_stage: Stage | None, head: torch.Tensor | None) -> np.ndarray:
    """Return a matrix with the stage's units on axis 0 or 1 (see outgoing_axis)."""
    if next_stage is None:
        weight, next_kind, units = head, "linear", stage.weight.shape[0]
    else:
        weight, next_kind, units = next_stage.weight, next_stage.kind, stage.weight.shape[0]
    w = weight.detach().float().cpu()
    if next_kind == "conv":  # [C_next, units, kh, kw] -> [units, C_next*kh*kw]
        return w.transpose(0, 1).flatten(1).numpy().astype(np.float64)
    if stage.kind == "conv":  # [out, units*kk] -> [units, out*kk]
        w = w.reshape(w.shape[0], units, -1).transpose(0, 1).flatten(1)
        return w.numpy().astype(np.float64)
    return w.numpy().astype(np.float64)  # [out, units]


def outgoing_axis(stage: Stage, next_stage: Stage | None) -> int:
    if stage.kind == "conv":
        return 1
    if next_stage is not None and next_stage.kind == "conv":
        return 1
    return 0


def weight_stats(matrix: np.ndarray, axis: int) -> dict[str, np.ndarray]:
    return {
        "mean": matrix.mean(axis=axis),
        "mean_abs": np.abs(matrix).mean(axis=axis),
        "fraction_positive": (matrix > 0.0).mean(axis=axis),
    }


def safe_corr(function: Any, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r, p = function(a, b)
        except Exception:
            return float("nan"), float("nan")
    return float(r), float(p)


def load_model_and_loaders(cfg: dict[str, Any], results_root: Path, experiment: str, device: torch.device):
    loaders = make_loaders(cfg)
    model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes)
    checkpoint_path = results_root / experiment / "checkpoint_best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    model.eval().to(device)
    return model, loaders


@torch.no_grad()
def per_neuron_rates(
    model: torch.nn.Module,
    stages: list[Stage],
    loader: Any,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Mean spikes per unit per timestep (per spatial position for conv layers)."""
    counts = {s.name: torch.zeros(s.weight.shape[0], dtype=torch.float64) for s in stages}
    positions = {s.name: 0 for s in stages}
    handles = []

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            if output.dim() == 5:
                total = output.detach().to(torch.float64).sum(dim=(0, 1, 3, 4)).cpu()
                # per-channel positions: timesteps x batch x height x width
                steps = int(output.shape[0] * output.shape[1] * np.prod(output.shape[3:], dtype=int))
            else:
                total = output.detach().to(torch.float64).sum(dim=(0, 1)).cpu()
                steps = int(output.shape[0] * output.shape[1])
            counts[name] += total
            positions[name] += steps

        return hook

    for stage in stages:
        handles.append(stage.neuron.register_forward_hook(make_hook(stage.name)))
    prev_positions = dict(positions)
    stats_weighted = {name: 0.0 for name in counts}
    for x, _ in loader:
        _, stats = model(x.to(device), return_stats=True)
        for name in counts:
            batch_positions = positions[name] - prev_positions[name]
            stats_weighted[name] += stats.layer_rates[name] * batch_positions
            prev_positions[name] = positions[name]
    for handle in handles:
        handle.remove()
    rates = {}
    for name in counts:
        rates[name] = (counts[name] / max(positions[name], 1)).float()
        stats_rate = stats_weighted[name] / max(positions[name], 1)
        print(f"  sanity {name}: hook {float(rates[name].mean()):.6f} "
              f"vs stats {stats_rate:.6f}", flush=True)
    return rates


def correlation_rows(
    rate: np.ndarray,
    stats: dict[str, np.ndarray],
    meta: dict[str, Any],
    stage: Stage,
    is_first: bool,
    is_last: bool,
    direction: str,
) -> list[dict[str, Any]]:
    rows = []
    for key in ("mean", "mean_abs"):
        value = stats[key]
        pr, pp = safe_corr(sps.pearsonr, rate, value)
        sr, sp = safe_corr(sps.spearmanr, rate, value)
        rows.append({
            **meta,
            "layer": stage.name,
            "direction": direction,
            "weight_stat": key,
            "is_first_layer": is_first,
            "is_last_layer": is_last,
            "n": int(rate.size),
            "weight_mean_overall": float(np.nanmean(value)),
            "pearson_r": pr,
            "pearson_p": pp,
            "spearman_rho": sr,
            "spearman_p": sp,
        })
    return rows


def make_deciles(rate: np.ndarray, value: np.ndarray, n_bins: int) -> list[dict[str, Any]]:
    order = np.argsort(rate, kind="stable")
    rows = []
    for index, idx in enumerate(np.array_split(order, n_bins)):
        if idx.size == 0:
            continue
        rate_bin, value_bin = rate[idx], value[idx]
        rows.append({
            "decile": index + 1,
            "n": int(idx.size),
            "rate_min": float(rate_bin.min()),
            "rate_max": float(rate_bin.max()),
            "rate_mean": float(rate_bin.mean()),
            "weight_mean": float(value_bin.mean()),
            "weight_sem": float(value_bin.std() / np.sqrt(idx.size)),
            "weight_abs_mean": float(np.abs(value_bin).mean()),
            "fraction_positive_neurons": float((value_bin > 0.0).mean()),
        })
    return rows


def analyze_run(
    experiment: str,
    meta: dict[str, Any],
    config_path: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    cfg["dataset"]["loader"]["num_workers"] = args.num_workers
    if args.eval_batch_size is not None:
        cfg["dataset"]["loader"]["eval_batch_size"] = args.eval_batch_size
    if args.max_samples > 0:
        cfg["dataset"]["test_subset"] = args.max_samples
    if meta.get("width") is not None and meta.get("depth") is not None:
        cfg.setdefault("model", {})["hidden_layers"] = [meta["width"]] * meta["depth"]
    model, loaders = load_model_and_loaders(cfg, Path(args.results_root), experiment, device)
    loader = getattr(loaders, args.split)
    if loader is None:
        raise ValueError(f"Split {args.split} not available for {experiment}")
    n_samples = len(loader.dataset)
    stages = model_stages(model)
    head = head_weight(model)

    print(f"[{experiment}] rates over {n_samples} samples "
          f"({stages[0].name}..{stages[-1].name}) ...", flush=True)
    rates = per_neuron_rates(model, stages, loader, device)

    corr_rows: list[dict[str, Any]] = []
    neuron_rows: list[dict[str, Any]] = []
    decile_rows: list[dict[str, Any]] = []
    layer_rates: dict[str, float] = {}
    group_pool: dict[tuple[str, str], dict[str, list[tuple[np.ndarray, np.ndarray]]]] = defaultdict(
        lambda: defaultdict(list))
    for idx, stage in enumerate(stages):
        next_stage = stages[idx + 1] if idx + 1 < len(stages) else None
        rate = rates[stage.name].numpy().astype(np.float64)
        stats_by_direction = {
            "incoming": weight_stats(incoming_matrix(stage), axis=1),
            "outgoing": weight_stats(
                outgoing_matrix(stage, next_stage, head), axis=outgoing_axis(stage, next_stage)),
        }
        for direction, stats in stats_by_direction.items():
            corr_rows.extend(correlation_rows(
                rate, stats, meta, stage, is_first=idx == 0, is_last=next_stage is None, direction=direction))
            for row in make_deciles(rate, stats["mean"], args.num_bins):
                decile_rows.append({**meta, "scope": experiment, "layer": stage.name,
                                    "direction": direction, **row})
            group_pool[(meta["dataset"], meta["family"], stage.name)][direction].append(
                (rate, stats["mean"]))
        if args.neuron_csv:
            for unit in range(rate.size):
                neuron_rows.append({
                    **meta,
                    "layer": stage.name,
                    "unit": unit,
                    "rate": float(rate[unit]),
                    "mean_incoming": float(stats_by_direction["incoming"]["mean"][unit]),
                    "mean_abs_incoming": float(stats_by_direction["incoming"]["mean_abs"][unit]),
                    "fraction_positive_incoming": float(
                        stats_by_direction["incoming"]["fraction_positive"][unit]),
                    "mean_outgoing": float(stats_by_direction["outgoing"]["mean"][unit]),
                    "mean_abs_outgoing": float(stats_by_direction["outgoing"]["mean_abs"][unit]),
                    "fraction_positive_outgoing": float(
                        stats_by_direction["outgoing"]["fraction_positive"][unit]),
                })
        layer_rates[stage.name] = float(rate.mean())

    first, last = stages[0].name, stages[-1].name

    def pick(direction: str, layer: str | None = None) -> float:
        values = [r["pearson_r"] for r in corr_rows
                  if r["weight_stat"] == "mean" and r["direction"] == direction
                  and (layer is None or r["layer"] == layer)]
        return float(np.nanmean(values)) if values else float("nan")

    summary = {
        "in_first": pick("incoming", first),
        "in_mean": pick("incoming"),
        "out_mean": pick("outgoing"),
        "out_last": pick("outgoing", last),
        "n_layers": len(stages),
        "mean_incoming_weight": float(np.nanmean([r["weight_mean_overall"] for r in corr_rows
                                                  if r["weight_stat"] == "mean" and r["direction"] == "incoming"])),
    }
    return {
        "corr_rows": corr_rows,
        "neuron_rows": neuron_rows,
        "decile_rows": decile_rows,
        "group_pool": dict(group_pool),
        "summary": summary,
        "layer_rates": layer_rates,
        "n_samples": n_samples,
        "layer_names": [s.name for s in stages],
    }


def aggregate_seeds(corr_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in corr_rows:
        key = (row["dataset"], row["family"], row["variant"], row["width"], row["depth"],
               row["layer"], row["direction"], row["weight_stat"],
               row["is_first_layer"], row["is_last_layer"])
        groups[key].append(row)
    aggregated = []
    for key, rows in sorted(groups.items(), key=lambda item: [str(v) for v in item[0]]):
        pearson = np.array([r["pearson_r"] for r in rows], dtype=np.float64)
        spearman = np.array([r["spearman_rho"] for r in rows], dtype=np.float64)
        aggregated.append({
            "dataset": key[0], "family": key[1], "variant": key[2],
            "width": key[3], "depth": key[4], "layer": key[5],
            "direction": key[6], "weight_stat": key[7],
            "is_first_layer": key[8], "is_last_layer": key[9],
            "n_seeds": len(rows),
            "pearson_mean": float(np.nanmean(pearson)),
            "pearson_std": float(np.nanstd(pearson)),
            "spearman_mean": float(np.nanmean(spearman)),
            "spearman_std": float(np.nanstd(spearman)),
        })
    return aggregated


def fmt(value: Any, digits: int = 3) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "nan"
    return "nan" if not np.isfinite(value) else f"{value:+.{digits}f}"


def seed_group_label(row: dict[str, Any]) -> str:
    suffix = (row["variant"][len(row["dataset"]) + 1:] if row["variant"].startswith(row["dataset"])
              else row["variant"])
    for token in (f"_{row['family']}", "_mlp", "_matched"):
        suffix = suffix.replace(token, "")
    label = f"{row['dataset']}/{row['family']} {suffix or 'base'}"
    if row["width"] is not None:
        label += f" w{row['width']}d{row['depth']}"
    return label


def plot_dataset_family_heatmap(runs_summary: list[dict[str, Any]], out_path: Path) -> None:
    groups: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in runs_summary:
        key = (row["dataset"], row["family"])
        for cell in SUMMARY_CELLS:
            groups[key][cell].append(row[cell])
    if not groups:
        return
    keys = sorted(groups)
    data = np.array([[np.nanmean(groups[key][cell]) for cell in SUMMARY_CELLS] for key in keys])
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(keys) + 1.8))
    limit = float(np.nanmax(np.abs(data)))
    image = ax.imshow(data, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(SUMMARY_CELLS)))
    ax.set_xticklabels(SUMMARY_CELLS)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{key[0]}/{key[1]} (n={len(groups[key]['in_first'])})" for key in keys],
                       fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="Pearson r (rate vs mean connecting weight)")
    ax.set_title("Rate-weight correlation across datasets and neuron families\n(mean over runs; ±std across runs)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_width_depth(runs_summary: list[dict[str, Any]], out_path: Path) -> None:
    cells: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in runs_summary:
        if row["dataset"] != "shd" or row["width"] is None:
            continue
        if row["variant"] != f"shd_matched_{row['family']}_mlp":
            continue
        cells[(row["family"], row["width"], row["depth"])] = row
    if not cells:
        return
    families = sorted({key[0] for key in cells})
    widths = sorted({key[1] for key in cells})
    depths = sorted({key[2] for key in cells})
    fig, axes = plt.subplots(len(families), 2, figsize=(9.0, 2.9 * len(families)), squeeze=False)
    for row_idx, family in enumerate(families):
        for col_idx, direction in enumerate(("incoming", "outgoing")):
            ax = axes[row_idx][col_idx]
            cell_key = "in_mean" if direction == "incoming" else "out_mean"
            grid = np.full((len(depths), len(widths)), np.nan)
            for (fam, width, depth), row in cells.items():
                if fam == family:
                    grid[depths.index(depth), widths.index(width)] = row[cell_key]
            limit = max(float(np.nanmax(np.abs(grid))), 1e-6)
            image = ax.imshow(grid, cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set_xticks(range(len(widths)), [str(w) for w in widths])
            ax.set_yticks(range(len(depths)), [str(d) for d in depths])
            ax.set_xlabel("hidden width")
            ax.set_ylabel("hidden depth")
            ax.set_title(f"{family}: {direction} (r, mean over layers)", fontsize=9)
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    ax.text(j, i, f"{grid[i, j]:+.2f}", ha="center", va="center", fontsize=7)
            fig.colorbar(image, ax=ax)
    fig.suptitle("SHD width x depth sweep: rate-weight Pearson r", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_seed_consistency(corr_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Per-seed spread of in_first / out_last for groups with >= 3 seed replicates."""
    groups: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    seeds_of_group: dict[tuple, set] = defaultdict(set)
    for row in corr_rows:
        if row["weight_stat"] != "mean":
            continue
        key = (row["dataset"], row["family"], row["variant"], row["width"], row["depth"])
        seeds_of_group[key].add(row["seed"])
        if row["direction"] == "incoming" and row["is_first_layer"]:
            groups[key]["in_first"].append(row["pearson_r"])
        if row["direction"] == "outgoing" and row["is_last_layer"]:
            groups[key]["out_last"].append(row["pearson_r"])
    selected = [(key, values) for key, values in groups.items() if len(seeds_of_group[key]) >= 3]
    if not selected:
        return
    selected.sort(key=lambda item: seed_group_label({**{f: v for f, v in zip(
        ("dataset", "family", "variant", "width", "depth"), item[0])}, "seed": 0}))
    fig, ax = plt.subplots(figsize=(1.1 * len(selected) + 2.5, 4.5))
    offsets = {"in_first": -0.18, "out_last": 0.18}
    colors = {"in_first": "tab:blue", "out_last": "tab:red"}
    for x, (key, values) in enumerate(selected):
        label = seed_group_label(dict(zip(("dataset", "family", "variant", "width", "depth"), key)))
        for cell in ("in_first", "out_last"):
            y = values.get(cell, [])
            ax.scatter([x + offsets[cell]] * len(y), y, marker="o", s=22,
                       color=colors[cell], alpha=0.85,
                       label=cell if x == 0 else None)
            if y:
                ax.hlines(np.mean(y), x + offsets[cell] - 0.3, x + offsets[cell] + 0.3,
                          color=colors[cell], linewidth=1.6)
    ax.set_xticks(range(len(selected)))
    ax.set_xticklabels([seed_group_label(dict(zip(("dataset", "family", "variant",
                                                   "width", "depth"), key)))
                        for key, _ in selected], rotation=35, ha="right", fontsize=8)
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_ylabel("Pearson r (rate vs mean weight)")
    ax.set_title("Seed replicates (groups with >= 3 seeds; bars = seed means)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_readme(
    corr_rows: list[dict[str, Any]],
    runs_summary: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
    failures: list[tuple[str, str]],
    headline: dict[str, Any],
    args: argparse.Namespace,
) -> str:
    lines = [
        "# Firing rate vs. connecting weight across the result zoo",
        "",
        f"Analyzed runs over the `{args.split}` split (rates = mean spikes per unit per "
        "timestep; per spatial position for conv layers). Incoming weight of unit j = its row "
        "of the stage weight (conv filter j flattened); outgoing = its column/slice of the next "
        "stage weight (readout column for the last stage). Summary cells are Pearson r between "
        "per-unit rate and per-unit mean connecting weight: `in_first` = first layer incoming, "
        "`out_last` = last-layer outgoing, `in_mean`/`out_mean` = averaged over all layers.",
        "",
    ]
    if failures:
        lines += ["## Failed runs", ""]
        lines += [f"- `{name}`: {reason}" for name, reason in failures]
        lines += [""]

    groups: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in runs_summary:
        key = (row["dataset"], row["family"])
        for cell in SUMMARY_CELLS:
            groups[key][cell].append(row[cell])
    lines += [
        "## Cross-dataset summary (pooled over seeds / variants / width-depth of each dataset-family)",
        "",
        "| dataset | family | runs | " + " | ".join(SUMMARY_CELLS) + " |",
        "|---|---|---|" + "---|" * len(SUMMARY_CELLS),
    ]
    for (dataset, family), cells in sorted(groups.items()):
        values = [f"{fmt(np.nanmean(cells[cell]))}±{np.nanstd(cells[cell]):.3f}" for cell in SUMMARY_CELLS]
        lines.append(f"| {dataset} | {family} | {len(cells['in_first'])} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## Seed replicates (groups with >= 2 seed runs, Pearson r mean±std across seed runs)",
        "",
        "`first-in` = first layer incoming, `last-out` = last layer outgoing; full detail in `seeds.csv`.",
        "",
    ]
    compact = [r for r in seed_rows
               if r["weight_stat"] == "mean" and r["n_seeds"] >= 2
               and ((r["direction"] == "incoming" and r["is_first_layer"])
                    or (r["direction"] == "outgoing" and r["is_last_layer"]))]
    seed_table: dict[tuple, dict[str, str]] = defaultdict(dict)
    keys: dict[tuple, tuple] = {}
    for row in compact:
        key = (row["dataset"], row["family"], row["variant"], row["width"], row["depth"], row["n_seeds"])
        keys[key] = (row["dataset"], row["family"], row["variant"], row["width"], row["depth"], row["n_seeds"])
        column = "first-in" if row["direction"] == "incoming" else "last-out"
        seed_table[key][column] = f"{fmt(row['pearson_mean'])}±{row['pearson_std']:.3f}"
    for key in sorted(keys, key=lambda k: str(k[:4])):
        dataset, family, variant, width, depth, n_seeds = keys[key]
        wd = f" w{width}d{depth}" if width is not None else ""
        cells = seed_table[key]
        lines.append(f"- `{dataset}` {family} `{variant.replace('_matched', '')}{wd}` ({n_seeds} runs): "
                     + "; ".join(f"{col} {cells[col]}" for col in ("first-in", "last-out") if col in cells))

    shd_wd = [row for row in runs_summary
              if row["dataset"] == "shd" and row["width"] is not None
              and row["variant"] == f"shd_matched_{row['family']}_mlp"]
    if shd_wd:
        lines += [
            "",
            "## SHD width x depth sweep (base loss, single seed per cell)",
            "",
            "| family | width | depth | in_first | in_mean | out_mean | out_last |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in sorted(shd_wd, key=lambda r: (r["family"], r["width"], r["depth"])):
            lines.append(f"| {row['family']} | {row['width']} | {row['depth']} | "
                         + " | ".join(fmt(row[cell]) for cell in SUMMARY_CELLS) + " |")

    lines += [
        "",
        "## Headline (per run x layer x direction, mean-weight correlations)",
        "",
    ]
    for direction in DIRECTIONS:
        stats = headline[direction]
        lines.append(
            f"- {direction}: median r = {fmt(stats['median_r'])}; "
            f"{stats['fraction_positive'] * 100:.0f}% of cells positive; "
            f"{stats['fraction_positive_significant'] * 100:.0f}% positive and "
            f"{stats['fraction_negative_significant'] * 100:.0f}% negative at p<0.01 "
            f"({stats['n_cells']} cells)")
    lines += [
        "",
        "Figures: `dataset_family_heatmap.png`, `shd_width_depth_heatmap.png`, `seed_consistency.png`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", default=None,
                        help="Comma-separated experiment names (default: auto-discover).")
    parser.add_argument("--include", default=",".join(DEFAULT_INCLUDE),
                        help="Comma-separated regexes for auto-discovery.")
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--config-dir", default=str(ROOT / "config"))
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "rate_weight_relation_summary"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split", choices=("test", "val", "train"), default="test")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--num-bins", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=None,
                        help="Override the config's eval batch size (useful when GPU memory is tight).")
    parser.add_argument("--neuron-csv", action="store_true",
                        help="Also write the (large) per-neuron table.")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    config_dir = Path(args.config_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.experiments:
        runs = [name.strip() for name in args.experiments.split(",") if name.strip()]
    else:
        runs = discover_runs(results_root, tuple(args.include.split(",")))
    print(f"{len(runs)} runs selected on {device}", flush=True)

    all_corr: list[dict[str, Any]] = []
    runs_summary: list[dict[str, Any]] = []
    all_deciles: list[dict[str, Any]] = []
    all_neurons: list[dict[str, Any]] = []
    run_meta: dict[str, dict[str, Any]] = {}
    failures: list[tuple[str, str]] = []
    group_pool_total: dict[tuple[str, str, str], dict[str, list[tuple[np.ndarray, np.ndarray]]]] = defaultdict(
        lambda: defaultdict(list))

    for experiment in runs:
        try:
            overrides, config_path = resolve_experiment(experiment, config_dir)
            seed_match = SEED_PATTERN.search(experiment)
            width_match = WIDTH_DEPTH_PATTERN.search(experiment)
            meta = {
                "experiment": experiment,
                "dataset": dataset_of(experiment),
                "family": family_of(experiment),
                "variant": WIDTH_DEPTH_PATTERN.sub("", SEED_PATTERN.sub("", experiment)),
                "seed": int(seed_match.group(1)) if seed_match else overrides.get("seed"),
                "width": int(width_match.group(1)) if width_match else overrides.get("width"),
                "depth": int(width_match.group(2)) if width_match else overrides.get("depth"),
            }
            run_meta[experiment] = meta
            try:
                result = analyze_run(experiment, meta, config_path, args, device)
            except torch.cuda.OutOfMemoryError:
                print(f"[{experiment}] CUDA OOM -> retrying on CPU", flush=True)
                torch.cuda.empty_cache()
                result = analyze_run(experiment, meta, config_path, args, torch.device("cpu"))
        except Exception as error:  # keep going; report at the end
            failures.append((experiment, f"{type(error).__name__}: {error}"))
            print(f"[{experiment}] FAILED: {type(error).__name__}: {error}", flush=True)
            continue
        runs_summary.append({**meta, **result["summary"]})
        all_corr.extend(result["corr_rows"])
        all_deciles.extend(result["decile_rows"])
        all_neurons.extend(result["neuron_rows"])
        for (dataset, family, layer), directions in result["group_pool"].items():
            for direction, pairs in directions.items():
                group_pool_total[(dataset, family, layer)][direction].extend(pairs)
        print(f"[{experiment}] done: in_first={fmt(result['summary']['in_first'])} "
              f"out_last={fmt(result['summary']['out_last'])}", flush=True)

    # Pooled deciles per (dataset, family, layer).
    for (dataset, family, layer), directions in sorted(group_pool_total.items()):
        for direction, pairs in directions.items():
            rate = np.concatenate([pair[0] for pair in pairs])
            value = np.concatenate([pair[1] for pair in pairs])
            for row in make_deciles(rate, value, args.num_bins):
                all_deciles.append({
                    "experiment": f"group:{dataset}/{family}", "dataset": dataset,
                    "family": family, "variant": "all", "seed": None, "width": None,
                    "depth": None, "scope": f"group:{dataset}/{family}",
                    "layer": layer, "direction": direction, **row,
                })

    seed_rows = aggregate_seeds(all_corr)
    write_csv(output_dir / "correlations.csv", all_corr)
    write_csv(output_dir / "runs_summary.csv", runs_summary)
    write_csv(output_dir / "seeds.csv", seed_rows)
    write_csv(output_dir / "rate_deciles.csv", all_deciles)
    if args.neuron_csv:
        write_csv(output_dir / "neuron_rate_weight.csv", all_neurons)

    headline: dict[str, Any] = {
        "n_runs": len(run_meta),
        "n_failures": len(failures),
        "failed_runs": [name for name, _ in failures],
    }
    for direction in DIRECTIONS:
        cells = [r for r in all_corr
                 if r["weight_stat"] == "mean" and r["direction"] == direction]
        r_values = np.array([r["pearson_r"] for r in cells], dtype=np.float64)
        p_values = np.array([r["pearson_p"] for r in cells], dtype=np.float64)
        finite = np.isfinite(r_values)
        headline[direction] = {
            "n_cells": int(finite.sum()),
            "median_r": float(np.nanmedian(r_values)) if finite.any() else float("nan"),
            "fraction_positive": float(np.mean(r_values[finite] > 0.0)) if finite.any() else float("nan"),
            "fraction_positive_significant": float(
                np.mean((r_values[finite] > 0.0) & (p_values[finite] < 0.01))) if finite.any() else float("nan"),
            "fraction_negative_significant": float(
                np.mean((r_values[finite] < 0.0) & (p_values[finite] < 0.01))) if finite.any() else float("nan"),
        }
    (output_dir / "summary.json").write_text(
        json.dumps({"headline": headline, "runs": runs_summary}, indent=2, sort_keys=True, default=str)
        + "\n", encoding="utf-8")

    readme = build_readme(all_corr, runs_summary, seed_rows, failures, headline, args)
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    plot_dataset_family_heatmap(runs_summary, output_dir / "dataset_family_heatmap.png")
    plot_width_depth(runs_summary, output_dir / "shd_width_depth_heatmap.png")
    plot_seed_consistency(all_corr, output_dir / "seed_consistency.png")
    print(f"wrote outputs to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
