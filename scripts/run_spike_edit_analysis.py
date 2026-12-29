from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import make_loaders
from src.evaluate import evaluate
from src.models import build_model
from src.perturbation import TemporalPerturbation
from src.voltage_activity import voltage_recorders


OPERATIONS = ("spike_deletion", "spike_insertion")
SCHEMA_VERSION = 1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_levels(value: str) -> list[float]:
    levels = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not levels or any(level < 0.0 or level > 1.0 for level in levels):
        raise ValueError("--levels must contain comma-separated probabilities in [0, 1]")
    if len(set(levels)) != len(levels):
        raise ValueError("--levels must not contain duplicates")
    return levels


def level_key(level: float) -> str:
    return f"p_{str(level).replace('.', 'p')}"


def scoped_operation(operation: str, edit_scope: str) -> str:
    return operation if edit_scope == "sequence" else f"{operation}_per_timestep"


def device_from_config(cfg: dict[str, Any], override: str | None) -> torch.device:
    requested = str(override or cfg.get("device", "auto")).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"Requested {requested}, but CUDA is unavailable")
    return torch.device(requested)


def evaluate_condition(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    operation: str | None,
    level: float,
    repeats: int,
    base_seed: int,
    num_classes: int,
    temporal_loss: str,
    geometric_ratio: float,
    perturb_layer: str | None,
    exclude_perturb_layer: str | None,
) -> dict[str, Any]:
    accuracies: list[float] = []
    losses: list[float] = []
    per_class_accuracies: list[list[float]] = []
    before: list[dict[str, float]] = []
    after: list[dict[str, float]] = []
    for repeat in range(repeats):
        # The repeat index is shared by deletion and insertion, making the
        # stochastic accuracy observations paired at every edit budget.
        set_seed(base_seed + repeat)
        spec = (
            None
            if operation is None
            else TemporalPerturbation(
                operation,
                level,
                layer=perturb_layer,
                exclude_layer=exclude_perturb_layer,
            )
        )
        result = evaluate(
            model,
            loader,
            device,
            nn.CrossEntropyLoss(),
            num_classes=num_classes,
            temporal_loss=temporal_loss,
            temporal_loss_geometric_ratio=geometric_ratio,
            perturbation=spec,
        )
        accuracies.append(result.accuracy)
        losses.append(result.loss)
        per_class_accuracies.append(result.per_class_accuracy)
        before.append(result.layer_rates)
        after.append(result.layer_perturbed_rates)
    layers = sorted(set().union(*(item.keys() for item in before), *(item.keys() for item in after)))
    before_mean = {name: float(np.mean([item[name] for item in before])) for name in layers}
    after_mean = {name: float(np.mean([item[name] for item in after])) for name in layers}
    per_class_array = np.asarray(per_class_accuracies, dtype=np.float64)
    return {
        "schema_version": SCHEMA_VERSION,
        "repeats": repeats,
        "accuracies": accuracies,
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "losses": losses,
        "loss_mean": float(np.mean(losses)),
        "loss_std": float(np.std(losses)),
        "per_class_accuracies": per_class_accuracies,
        "per_class_accuracy_mean": np.nanmean(per_class_array, axis=0).tolist(),
        "per_class_accuracy_std": np.nanstd(per_class_array, axis=0).tolist(),
        "layer_rate_before": before_mean,
        "layer_rate_after": after_mean,
    }


def result_is_current(payload: dict[str, Any], repeats: int) -> bool:
    return (
        payload.get("schema_version") == SCHEMA_VERSION
        and payload.get("repeats") == repeats
        and len(payload.get("accuracies", [])) == repeats
    )


def has_per_class_accuracy(payload: dict[str, Any], num_classes: int) -> bool:
    return (
        len(payload.get("per_class_accuracy_mean", [])) == num_classes
        and len(payload.get("per_class_accuracy_std", [])) == num_classes
    )


def collect_examples(loader: Any, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    remaining = count
    for x, y in loader:
        take = min(remaining, x.shape[0])
        xs.append(x[:take].cpu())
        ys.append(y[:take].cpu())
        remaining -= take
        if remaining == 0:
            break
    if not xs:
        raise RuntimeError("The test loader did not yield any diagnostic samples")
    return torch.cat(xs), torch.cat(ys)


def set_recording(recorders: list[tuple[str, nn.Module]], enabled: bool) -> None:
    for _, module in recorders:
        module.record_voltage = enabled
        module.input_trace = None
        module.voltage_trace = None
        module.spike_trace = None


@torch.no_grad()
def diagnostic_forward(
    model: nn.Module,
    recorders: list[tuple[str, nn.Module]],
    x: torch.Tensor,
    device: torch.device,
    spec: TemporalPerturbation | None,
    seed: int,
) -> dict[str, Any]:
    set_seed(seed)
    model.eval()
    model.set_perturbation(spec)
    set_recording(recorders, True)
    logits, stats = model(x.to(device, non_blocking=True), return_stats=True, capture_example=True)
    traces = {}
    for name, module in recorders:
        voltage = getattr(module, "voltage_trace", None)
        spikes = getattr(module, "spike_trace", None)
        if voltage is not None and spikes is not None:
            traces[name] = (voltage.clone(), spikes.clone())
    set_recording(recorders, False)
    return {
        "predictions": logits.argmax(dim=1).cpu(),
        "confidence": logits.softmax(dim=1).max(dim=1).values.cpu(),
        "layer_examples": stats.layer_examples or {},
        "traces": traces,
    }


def activity_rows(runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for condition, run in runs.items():
        for layer, (raw, edited) in run["layer_examples"].items():
            raw_flat = raw.reshape(raw.shape[0], raw.shape[1], -1).float()
            edited_flat = edited.reshape(edited.shape[0], edited.shape[1], -1).float()
            for timestep in range(raw.shape[0]):
                raw_active = (raw_flat[timestep] != 0).sum(dim=1).float()
                edited_active = (edited_flat[timestep] != 0).sum(dim=1).float()
                inserted = ((raw_flat[timestep] == 0) & (edited_flat[timestep] != 0)).sum(dim=1).float()
                deleted = ((raw_flat[timestep] != 0) & (edited_flat[timestep] == 0)).sum(dim=1).float()
                rows.append({
                    "condition": condition,
                    "layer": layer,
                    "timestep": timestep,
                    "neurons": raw_flat.shape[2],
                    "active_before_mean": raw_active.mean().item(),
                    "active_after_mean": edited_active.mean().item(),
                    "active_after_fraction": (edited_active / raw_flat.shape[2]).mean().item(),
                    "inserted_mean": inserted.mean().item(),
                    "deleted_mean": deleted.mean().item(),
                })
    return rows


def write_activity(
    output_dir: Path, rows: list[dict[str, Any]], level: float, edit_scope: str
) -> None:
    fields = list(rows[0])
    with (output_dir / "active_neurons_over_time.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    layers = sorted({row["layer"] for row in rows})
    fig, axes = plt.subplots(len(layers), 1, figsize=(11, 3.2 * len(layers)), squeeze=False, sharex=True)
    colors = {"clean": "black", "deletion": "tab:blue", "insertion": "tab:red"}
    for ax, layer in zip(axes.flat, layers):
        for condition in ("clean", "deletion", "insertion"):
            selected = [row for row in rows if row["layer"] == layer and row["condition"] == condition]
            ax.plot(
                [row["timestep"] for row in selected],
                [row["active_after_mean"] for row in selected],
                label=condition,
                color=colors[condition],
                lw=1.4,
            )
        ax.set_title(layer)
        ax.set_ylabel("active neurons / sample")
        ax.grid(alpha=0.2)
        ax.legend(ncol=3)
    axes[-1, 0].set_xlabel("timestep")
    fig.suptitle(
        f"Hidden-layer activity under matched spike insertion and deletion "
        f"(p={level:g}, {edit_scope}-matched)",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "active_neurons_over_time.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_budget_audit(
    output_dir: Path,
    runs: dict[str, dict[str, Any]],
    level: float,
    edit_scope: str,
    perturb_layer: str | None,
    exclude_perturb_layer: str | None,
) -> None:
    rows: list[dict[str, Any]] = []
    for condition in ("deletion", "insertion"):
        for layer, (raw, edited) in runs[condition]["layer_examples"].items():
            raw_flat = raw.reshape(raw.shape[0], raw.shape[1], -1) != 0
            edited_flat = edited.reshape(edited.shape[0], edited.shape[1], -1) != 0
            original_per_timestep = raw_flat.sum(dim=2)
            original = original_per_timestep.sum(dim=0)
            layer_is_targeted = (
                (perturb_layer is None or perturb_layer == layer)
                and exclude_perturb_layer != layer
            )
            if not layer_is_targeted:
                requested = torch.zeros_like(original)
                requested_per_timestep = torch.zeros_like(original_per_timestep)
            elif edit_scope == "timestep":
                requested_per_timestep = torch.floor(
                    original_per_timestep.float() * level + 0.5
                ).long()
                requested = requested_per_timestep.sum(dim=0)
            else:
                requested = torch.floor(original.float() * level + 0.5).long()
            if condition == "insertion":
                realized = ((~raw_flat) & edited_flat).sum(dim=(0, 2))
                available_per_timestep = (~raw_flat).sum(dim=2)
            else:
                realized = (raw_flat & (~edited_flat)).sum(dim=(0, 2))
                available_per_timestep = original_per_timestep
            if not layer_is_targeted:
                capped_target = requested
                saturated = torch.zeros_like(requested, dtype=torch.bool)
            elif edit_scope == "timestep":
                capped_target = torch.minimum(
                    requested_per_timestep, available_per_timestep
                ).sum(dim=0)
                saturated = (requested_per_timestep > available_per_timestep).any(dim=0)
            else:
                available = available_per_timestep.sum(dim=0)
                capped_target = torch.minimum(requested, available)
                saturated = requested > available
            rows.append({
                "condition": condition,
                "layer": layer,
                "samples": original.numel(),
                "original_spikes_mean": original.float().mean().item(),
                "requested_edits_mean": requested.float().mean().item(),
                "realized_edits_mean": realized.float().mean().item(),
                "realized_to_original_ratio": (
                    realized.sum().float() / original.sum().clamp_min(1)
                ).item(),
                "exact_requested_count_fraction": (realized == requested).float().mean().item(),
                "exact_capped_target_fraction": (realized == capped_target).float().mean().item(),
                "saturated_samples": int(saturated.sum().item()),
            })
    with (output_dir / "edit_budget_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_voltage(
    output_dir: Path,
    runs: dict[str, dict[str, Any]],
    labels: torch.Tensor,
    max_neurons: int,
    level: float,
    edit_scope: str,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    clean_traces = runs["clean"]["traces"]
    common_layers = sorted(set(clean_traces) & set(runs["deletion"]["traces"]) & set(runs["insertion"]["traces"]))
    written: list[str] = []
    csv_rows: list[dict[str, Any]] = []
    for layer in common_layers:
        clean_v, clean_s = clean_traces[layer]
        deletion_v, deletion_s = runs["deletion"]["traces"][layer]
        insertion_v, insertion_s = runs["insertion"]["traces"][layer]
        shape = clean_v.shape
        clean_flat = clean_v.reshape(shape[0], shape[1], -1).numpy()
        deletion_flat = deletion_v.reshape(shape[0], shape[1], -1).numpy()
        insertion_flat = insertion_v.reshape(shape[0], shape[1], -1).numpy()
        spike_arrays = {
            "clean": clean_s.reshape(shape[0], shape[1], -1).numpy(),
            "deletion": deletion_s.reshape(shape[0], shape[1], -1).numpy(),
            "insertion": insertion_s.reshape(shape[0], shape[1], -1).numpy(),
        }
        sample_scores = (
            np.abs(deletion_flat - clean_flat).mean(axis=(0, 2))
            + np.abs(insertion_flat - clean_flat).mean(axis=(0, 2))
        )
        sample = int(np.argmax(sample_scores))
        neuron_scores = (
            np.abs(deletion_flat[:, sample] - clean_flat[:, sample]).mean(axis=0)
            + np.abs(insertion_flat[:, sample] - clean_flat[:, sample]).mean(axis=0)
        )
        # An edit is applied after a layer emits its spikes, so the first
        # hidden layer's own voltage is normally identical to clean. Only
        # report layers whose membrane dynamics were actually affected by an
        # upstream spike edit.
        if not np.any(neuron_scores > 1e-12):
            continue
        neurons = np.argsort(-neuron_scores)[:max_neurons]
        arrays = {"clean": clean_flat, "deletion": deletion_flat, "insertion": insertion_flat}
        fig, axes = plt.subplots(len(neurons), 1, figsize=(12, max(3.5, 2.0 * len(neurons))), sharex=True)
        axes = np.atleast_1d(axes)
        colors = {"clean": "black", "deletion": "tab:blue", "insertion": "tab:red"}
        for ax, neuron in zip(axes, neurons):
            for condition, array in arrays.items():
                values = array[:, sample, neuron]
                ax.plot(values, color=colors[condition], lw=1.15, label=condition)
                spike_times = np.flatnonzero(spike_arrays[condition][:, sample, neuron] != 0)
                if spike_times.size:
                    ax.scatter(spike_times, values[spike_times], color=colors[condition], s=12, alpha=0.75)
                for timestep, voltage in enumerate(values):
                    csv_rows.append({
                        "layer": layer,
                        "sample": sample,
                        "label": int(labels[sample]),
                        "neuron": int(neuron),
                        "condition": condition,
                        "timestep": timestep,
                        "voltage": float(voltage),
                        "spike": int(spike_arrays[condition][timestep, sample, neuron] != 0),
                        "selection_score": float(neuron_scores[neuron]),
                    })
            ax.set_ylabel(f"n{int(neuron)}")
            ax.grid(alpha=0.18)
        axes[0].legend(ncol=3, loc="upper right")
        axes[-1].set_xlabel("timestep")
        fig.suptitle(
            f"{layer}: {len(neurons)} neurons with largest voltage response at p={level:g} "
            f"({edit_scope}-matched; sample {sample}, label {int(labels[sample])})",
            y=1.01,
        )
        fig.tight_layout()
        filename = f"affected_voltage_{layer}.png"
        fig.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)
        written.append(filename)
    if csv_rows:
        with (output_dir / "affected_neuron_voltage.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
    return written


def write_spike_difference(
    output_dir: Path,
    runs: dict[str, dict[str, Any]],
    labels: torch.Tensor,
    max_neurons: int,
    level: float,
    edit_scope: str,
) -> list[str]:
    """Plot neurons ranked by output-spike mismatch rather than voltage change."""

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    clean_traces = runs["clean"]["traces"]
    common_layers = sorted(
        set(clean_traces)
        & set(runs["deletion"]["traces"])
        & set(runs["insertion"]["traces"])
    )
    written: list[str] = []
    csv_rows: list[dict[str, Any]] = []
    for layer in common_layers:
        clean_spikes = clean_traces[layer][1]
        deletion_spikes = runs["deletion"]["traces"][layer][1]
        insertion_spikes = runs["insertion"]["traces"][layer][1]
        shape = clean_spikes.shape
        arrays = {
            "clean": (clean_spikes.reshape(shape[0], shape[1], -1) != 0).numpy(),
            "deletion": (deletion_spikes.reshape(shape[0], shape[1], -1) != 0).numpy(),
            "insertion": (insertion_spikes.reshape(shape[0], shape[1], -1) != 0).numpy(),
        }
        clean = arrays["clean"]
        sample_scores = (
            np.not_equal(arrays["deletion"], clean).sum(axis=(0, 2))
            + np.not_equal(arrays["insertion"], clean).sum(axis=(0, 2))
        )
        sample = int(np.argmax(sample_scores))
        neuron_scores = (
            np.not_equal(arrays["deletion"][:, sample], clean[:, sample]).sum(axis=0)
            + np.not_equal(arrays["insertion"][:, sample], clean[:, sample]).sum(axis=0)
        )
        if not np.any(neuron_scores > 0):
            continue
        neurons = np.argsort(-neuron_scores)[:max_neurons]
        fig, axes = plt.subplots(
            len(neurons), 1, figsize=(12, max(3.5, 1.65 * len(neurons))), sharex=True
        )
        axes = np.atleast_1d(axes)
        colors = {"clean": "black", "deletion": "tab:blue", "insertion": "tab:red"}
        y_positions = {"clean": 2, "deletion": 1, "insertion": 0}
        for ax, neuron in zip(axes, neurons):
            for condition, spikes in arrays.items():
                spike_times = np.flatnonzero(spikes[:, sample, neuron])
                if spike_times.size:
                    ax.scatter(
                        spike_times,
                        np.full(spike_times.shape, y_positions[condition]),
                        marker="|",
                        s=90,
                        linewidths=1.5,
                        color=colors[condition],
                        label=condition,
                    )
                for timestep, spike in enumerate(spikes[:, sample, neuron]):
                    csv_rows.append({
                        "layer": layer,
                        "sample": sample,
                        "label": int(labels[sample]),
                        "neuron": int(neuron),
                        "condition": condition,
                        "timestep": timestep,
                        "spike": int(spike),
                        "selection_mismatch_bins": int(neuron_scores[neuron]),
                    })
            ax.set_yticks([0, 1, 2], ["insert", "delete", "clean"])
            ax.set_ylim(-0.55, 2.55)
            ax.set_ylabel(f"n{int(neuron)}", rotation=0, labelpad=22)
            ax.grid(axis="x", alpha=0.18)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        if handles:
            axes[0].legend(handles, legend_labels, ncol=3, loc="upper right")
        axes[-1].set_xlabel("timestep")
        axes[-1].set_xlim(-0.5, shape[0] - 0.5)
        fig.suptitle(
            f"{layer}: {len(neurons)} neurons with largest spike-train difference at p={level:g} "
            f"({edit_scope}-matched; sample {sample}, label {int(labels[sample])})",
            y=1.01,
        )
        fig.tight_layout()
        filename = f"affected_spike_{layer}.png"
        fig.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)
        written.append(filename)
    if csv_rows:
        with (output_dir / "affected_neuron_spikes.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
    return written


def next_layer_spike_state_rows(
    clean_run: dict[str, Any],
    targeted_runs: dict[str, dict[str, dict[str, Any]]],
    layer_order: list[str],
) -> list[dict[str, Any]]:
    """Measure the direct, same-timestep response to an isolated layer edit.

    ``targeted_runs[condition][source]`` must contain a forward pass where only
    ``source`` was edited.  The next layer's raw (pre-edit) spikes can then be
    compared with clean without contamination from edits applied at that next
    layer.  Rows are sample-level so insertion/deletion comparisons remain
    inspectable rather than being reduced to one aggregate number.
    """

    clean_examples = clean_run["layer_examples"]
    rows: list[dict[str, Any]] = []
    for source_layer, target_layer in zip(layer_order, layer_order[1:]):
        clean_source = clean_examples[source_layer][0].reshape(
            clean_examples[source_layer][0].shape[0],
            clean_examples[source_layer][0].shape[1],
            -1,
        ) != 0
        clean_target = clean_examples[target_layer][0].reshape(
            clean_examples[target_layer][0].shape[0],
            clean_examples[target_layer][0].shape[1],
            -1,
        ) != 0
        for condition in ("deletion", "insertion"):
            examples = targeted_runs[condition][source_layer]["layer_examples"]
            edited_source = examples[source_layer][1].reshape_as(clean_source) != 0
            perturbed_target = examples[target_layer][0].reshape_as(clean_target) != 0
            source_edits = clean_source != edited_source
            edited_sample_timesteps = source_edits.any(dim=2)
            target_changed = clean_target != perturbed_target
            target_turned_on = (~clean_target) & perturbed_target
            target_turned_off = clean_target & (~perturbed_target)
            immediate_mask = edited_sample_timesteps.unsqueeze(2).expand_as(target_changed)
            for sample in range(clean_source.shape[1]):
                sample_immediate_mask = immediate_mask[:, sample]
                immediate_bins = int(sample_immediate_mask.sum().item())
                immediate_changes = int(
                    (target_changed[:, sample] & sample_immediate_mask).sum().item()
                )
                edit_count = int(source_edits[:, sample].sum().item())
                rows.append({
                    "condition": condition,
                    "source_layer": source_layer,
                    "target_layer": target_layer,
                    "sample": sample,
                    "timesteps": clean_source.shape[0],
                    "source_neurons": clean_source.shape[2],
                    "target_neurons": clean_target.shape[2],
                    "source_edits": edit_count,
                    "edited_timesteps": int(edited_sample_timesteps[:, sample].sum().item()),
                    "immediate_target_bins": immediate_bins,
                    "immediate_state_changes": immediate_changes,
                    "immediate_0_to_1": int(
                        (target_turned_on[:, sample] & sample_immediate_mask).sum().item()
                    ),
                    "immediate_1_to_0": int(
                        (target_turned_off[:, sample] & sample_immediate_mask).sum().item()
                    ),
                    "immediate_state_change_fraction": (
                        immediate_changes / immediate_bins if immediate_bins else 0.0
                    ),
                    "immediate_changes_per_source_edit": (
                        immediate_changes / edit_count if edit_count else 0.0
                    ),
                    "trajectory_state_changes": int(target_changed[:, sample].sum().item()),
                    "trajectory_state_change_fraction": target_changed[:, sample].float().mean().item(),
                })
    return rows


def write_next_layer_spike_state(
    output_dir: Path,
    clean_run: dict[str, Any],
    targeted_runs: dict[str, dict[str, dict[str, Any]]],
    layer_order: list[str],
    level: float,
) -> tuple[str, str]:
    rows = next_layer_spike_state_rows(clean_run, targeted_runs, layer_order)
    detail_name = "next_layer_immediate_spike_state_by_sample.csv"
    with (output_dir / detail_name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows: list[dict[str, Any]] = []
    for source_layer, target_layer in zip(layer_order, layer_order[1:]):
        by_condition = {
            condition: [
                row for row in rows
                if row["source_layer"] == source_layer and row["condition"] == condition
            ]
            for condition in ("deletion", "insertion")
        }
        values: dict[str, dict[str, float | int]] = {}
        for condition, selected in by_condition.items():
            source_edits = sum(int(row["source_edits"]) for row in selected)
            immediate_bins = sum(int(row["immediate_target_bins"]) for row in selected)
            immediate_changes = sum(int(row["immediate_state_changes"]) for row in selected)
            trajectory_bins = sum(
                int(row["timesteps"]) * int(row["target_neurons"]) for row in selected
            )
            trajectory_changes = sum(int(row["trajectory_state_changes"]) for row in selected)
            values[condition] = {
                "source_edits": source_edits,
                "edited_sample_timesteps": sum(int(row["edited_timesteps"]) for row in selected),
                "immediate_state_changes": immediate_changes,
                "immediate_0_to_1": sum(int(row["immediate_0_to_1"]) for row in selected),
                "immediate_1_to_0": sum(int(row["immediate_1_to_0"]) for row in selected),
                "immediate_state_change_fraction": (
                    immediate_changes / immediate_bins if immediate_bins else 0.0
                ),
                "immediate_changes_per_source_edit": (
                    immediate_changes / source_edits if source_edits else 0.0
                ),
                "trajectory_state_change_fraction": (
                    trajectory_changes / trajectory_bins if trajectory_bins else 0.0
                ),
            }
        deletion = values["deletion"]
        insertion = values["insertion"]
        summary_rows.append({
            "level": level,
            "source_layer": source_layer,
            "target_layer": target_layer,
            **{f"deletion_{key}": value for key, value in deletion.items()},
            **{f"insertion_{key}": value for key, value in insertion.items()},
            "insertion_minus_deletion_immediate_fraction": (
                float(insertion["immediate_state_change_fraction"])
                - float(deletion["immediate_state_change_fraction"])
            ),
            "insertion_to_deletion_immediate_fraction_ratio": (
                float(insertion["immediate_state_change_fraction"])
                / float(deletion["immediate_state_change_fraction"])
                if float(deletion["immediate_state_change_fraction"]) > 0.0
                else float("nan")
            ),
        })

    summary_name = "next_layer_immediate_spike_state_summary.csv"
    with (output_dir / summary_name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    transitions = [f"{row['source_layer']} → {row['target_layer']}" for row in summary_rows]
    x = np.arange(len(transitions))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(7.0, 2.2 * len(transitions)), 4.6))
    ax.bar(
        x - width / 2,
        [row["deletion_immediate_state_change_fraction"] for row in summary_rows],
        width,
        label="deletion",
        color="tab:blue",
    )
    ax.bar(
        x + width / 2,
        [row["insertion_immediate_state_change_fraction"] for row in summary_rows],
        width,
        label="insertion",
        color="tab:red",
    )
    ax.set_xticks(x, transitions)
    ax.set_ylabel("next-layer spike-state change fraction")
    ax.set_title(f"Direct same-timestep response to isolated source-layer edits (p={level:g})")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    plot_name = "next_layer_immediate_spike_state.png"
    fig.savefig(output_dir / plot_name, dpi=180)
    plt.close(fig)
    return summary_name, plot_name


def write_diagnostic_predictions(
    output_dir: Path,
    runs: dict[str, dict[str, Any]],
    labels: torch.Tensor,
) -> None:
    fields = [
        "sample", "label", "clean_prediction", "deletion_prediction", "insertion_prediction",
        "clean_confidence", "deletion_confidence", "insertion_confidence",
        "deletion_changed_prediction", "insertion_changed_prediction",
    ]
    with (output_dir / "diagnostic_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sample, label in enumerate(labels.tolist()):
            clean_prediction = int(runs["clean"]["predictions"][sample])
            deletion_prediction = int(runs["deletion"]["predictions"][sample])
            insertion_prediction = int(runs["insertion"]["predictions"][sample])
            writer.writerow({
                "sample": sample,
                "label": label,
                "clean_prediction": clean_prediction,
                "deletion_prediction": deletion_prediction,
                "insertion_prediction": insertion_prediction,
                "clean_confidence": float(runs["clean"]["confidence"][sample]),
                "deletion_confidence": float(runs["deletion"]["confidence"][sample]),
                "insertion_confidence": float(runs["insertion"]["confidence"][sample]),
                "deletion_changed_prediction": int(deletion_prediction != clean_prediction),
                "insertion_changed_prediction": int(insertion_prediction != clean_prediction),
            })


def write_per_class_accuracy(
    output_dir: Path,
    clean: dict[str, Any],
    deletion: dict[str, Any],
    insertion: dict[str, Any],
    level: float,
    edit_scope: str,
) -> None:
    conditions = {"clean": clean, "deletion": deletion, "insertion": insertion}
    rows: list[dict[str, Any]] = []
    for condition, payload in conditions.items():
        means = payload["per_class_accuracy_mean"]
        stds = payload["per_class_accuracy_std"]
        for class_id, (mean, std) in enumerate(zip(means, stds)):
            rows.append({
                "class_id": class_id,
                "condition": condition,
                "level": 0.0 if condition == "clean" else level,
                "accuracy_mean": float(mean),
                "accuracy_std": float(std),
                "repeats": int(payload["repeats"]),
            })
    with (output_dir / "per_class_accuracy.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    num_classes = len(clean["per_class_accuracy_mean"])
    class_ids = np.arange(num_classes)
    colors = {"clean": "black", "deletion": "tab:blue", "insertion": "tab:red"}
    fig, ax = plt.subplots(figsize=(max(10, 0.38 * num_classes), 4.8))
    for condition, payload in conditions.items():
        mean = np.asarray(payload["per_class_accuracy_mean"], dtype=float)
        std = np.asarray(payload["per_class_accuracy_std"], dtype=float)
        ax.plot(class_ids, mean, marker="o", ms=3.5, lw=1.25, color=colors[condition], label=condition)
        if condition != "clean":
            ax.fill_between(class_ids, mean - std, mean + std, color=colors[condition], alpha=0.12)
    ax.set_xticks(class_ids)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("class ID")
    ax.set_ylabel("test accuracy")
    ax.set_title(f"Per-class accuracy at p={level:g} ({edit_scope}-matched)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output_dir / "per_class_accuracy.png", dpi=180)
    plt.close(fig)


def plot_dose_response(path: Path, rows: list[dict[str, Any]], clean_accuracy: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    colors = {"spike_deletion": "tab:blue", "spike_insertion": "tab:red"}
    labels = {"spike_deletion": "deletion", "spike_insertion": "insertion"}
    for operation in OPERATIONS:
        selected = [row for row in rows if row["operation"] == operation]
        x = np.asarray([row["level"] for row in selected]) * 100.0
        accuracy = np.asarray([row["accuracy_mean"] for row in selected])
        std = np.asarray([row["accuracy_std"] for row in selected])
        axes[0].errorbar(x, accuracy, yerr=std, marker="o", capsize=3, color=colors[operation], label=labels[operation])
        axes[1].plot(x, clean_accuracy - accuracy, marker="o", color=colors[operation], label=labels[operation])
    axes[0].axhline(clean_accuracy, color="0.4", ls="--", lw=1, label="clean")
    axes[0].set_ylabel("test accuracy")
    axes[1].set_ylabel("accuracy decrease from clean")
    for ax in axes:
        ax.set_xlabel("edited spikes (% of existing spike count)")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Focused matched-budget spike insertion/deletion analysis.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--levels", default="0.01,0.025,0.05,0.075,0.1,0.15,0.2,0.3,0.4,0.5")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--edit-scope",
        choices=("sequence", "timestep"),
        default="sequence",
        help="Match edit counts over the full sequence or independently within each timestep.",
    )
    parser.add_argument(
        "--perturb-layer",
        default=None,
        help="Apply edits only after this spiking layer (for example, hidden0).",
    )
    parser.add_argument(
        "--exclude-perturb-layer",
        default=None,
        help="Apply edits to every spiking layer except this one.",
    )
    parser.add_argument("--diagnostic-level", type=float, default=0.2)
    parser.add_argument(
        "--diagnostic-levels",
        default=None,
        help="Comma-separated diagnostic budgets; overrides --diagnostic-level.",
    )
    parser.add_argument("--diagnostic-samples", type=int, default=16)
    parser.add_argument("--voltage-neurons", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument(
        "--hidden-width",
        type=int,
        help="Override every MLP hidden-layer width (requires --hidden-depth).",
    )
    parser.add_argument(
        "--hidden-depth",
        type=int,
        help="Override the number of MLP hidden layers (requires --hidden-width).",
    )
    parser.add_argument(
        "--disallow-geometric-loss",
        action="store_true",
        help="Fail if checkpoint metadata says the model was trained with geometric temporal loss.",
    )
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.diagnostic_samples < 1 or args.voltage_neurons < 1:
        parser.error("repeat, sample, and neuron counts must be positive")
    diagnostic_levels = (
        parse_levels(args.diagnostic_levels)
        if args.diagnostic_levels is not None
        else [args.diagnostic_level]
    )
    if any(not 0.0 <= level <= 1.0 for level in diagnostic_levels):
        parser.error("diagnostic levels must be in [0, 1]")
    levels = parse_levels(args.levels)

    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    condition_dir = output_dir / "conditions"
    condition_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)
    if (args.hidden_width is None) != (args.hidden_depth is None):
        parser.error("--hidden-width and --hidden-depth must be provided together")
    if args.hidden_width is not None and args.hidden_depth is not None:
        if args.hidden_width < 1 or args.hidden_depth < 2:
            parser.error("width must be positive and depth must be at least 2 for next-layer diagnostics")
        model_cfg = cfg.setdefault("model", {})
        if not isinstance(model_cfg, dict):
            parser.error("config field 'model' must be a mapping")
        model_cfg["hidden_layers"] = [args.hidden_width] * args.hidden_depth
    device = device_from_config(cfg, args.device)
    loader_cfg = cfg.setdefault("dataset", {}).setdefault("loader", {})
    if args.num_workers is not None:
        loader_cfg["num_workers"] = args.num_workers
    if args.eval_batch_size is not None:
        loader_cfg["eval_batch_size"] = args.eval_batch_size
    loader_cfg["pin_memory"] = device.type == "cuda"
    loaders = make_loaders(cfg)
    model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes).to(device)
    available_layers = [name for name, _ in voltage_recorders(model)]
    if args.perturb_layer is not None and args.exclude_perturb_layer is not None:
        parser.error("Use either --perturb-layer or --exclude-perturb-layer, not both")
    if args.perturb_layer is not None and args.perturb_layer not in available_layers:
        parser.error(
            f"Unknown --perturb-layer {args.perturb_layer!r}; available layers: "
            f"{', '.join(available_layers)}"
        )
    if (
        args.exclude_perturb_layer is not None
        and args.exclude_perturb_layer not in available_layers
    ):
        parser.error(
            f"Unknown --exclude-perturb-layer {args.exclude_perturb_layer!r}; "
            f"available layers: {', '.join(available_layers)}"
        )
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    checkpoint_cfg = state.get("config", {}) if isinstance(state, dict) else {}
    if not isinstance(checkpoint_cfg, dict):
        checkpoint_cfg = {}
    train_cfg = checkpoint_cfg.get("train", cfg.get("train", {}))
    temporal_loss = str(train_cfg.get("temporal_loss", "mean")).lower()
    geometric_ratio = float(train_cfg.get("temporal_loss_geometric_ratio", 10.0))
    if args.disallow_geometric_loss and temporal_loss == "geometric":
        raise SystemExit(
            f"Checkpoint {checkpoint_path} uses geometric temporal loss; "
            "this run requires a normal/non-geometric checkpoint"
        )
    seed = int(checkpoint_cfg.get("seed", cfg.get("seed", 0))) + 50_000

    clean_path = condition_dir / "clean.json"
    clean = json.loads(clean_path.read_text()) if clean_path.exists() and not args.restart else {}
    if not result_is_current(clean, 1) or not has_per_class_accuracy(clean, loaders.num_classes):
        clean = evaluate_condition(
            model, loaders.test, device, None, 0.0, 1, seed,
            loaders.num_classes, temporal_loss, geometric_ratio, args.perturb_layer,
            args.exclude_perturb_layer,
        )
        clean_path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    clean_accuracy = float(clean["accuracy_mean"])
    rows: list[dict[str, Any]] = []
    for operation in OPERATIONS:
        for level in levels:
            key = f"{operation}_{str(level).replace('.', 'p')}"
            path = condition_dir / f"{key}.json"
            payload = json.loads(path.read_text()) if path.exists() and not args.restart else {}
            needs_per_class = any(
                np.isclose(level, diagnostic_level) for diagnostic_level in diagnostic_levels
            )
            is_current = result_is_current(payload, args.repeats)
            if is_current and (not needs_per_class or has_per_class_accuracy(payload, loaders.num_classes)):
                print(f"[resume] {operation} p={level:g}", flush=True)
            else:
                action = "augment per-class" if is_current else "run"
                print(f"[{action}] {operation} p={level:g}", flush=True)
                payload = evaluate_condition(
                    model, loaders.test, device, scoped_operation(operation, args.edit_scope),
                    level, args.repeats, seed + int(round(level * 100_000)),
                    loaders.num_classes, temporal_loss, geometric_ratio,
                    args.perturb_layer,
                    args.exclude_perturb_layer,
                )
                path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            rows.append({
                "operation": operation,
                "level": level,
                "edited_spike_percent": 100.0 * level,
                "clean_accuracy": clean_accuracy,
                "accuracy_gap": clean_accuracy - float(payload["accuracy_mean"]),
                **payload,
            })

    summary_fields = [
        "operation", "level", "edited_spike_percent", "repeats", "clean_accuracy",
        "accuracy_mean", "accuracy_std", "accuracy_gap", "loss_mean", "loss_std",
    ]
    with (output_dir / "spike_edit_dose_response.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in summary_fields} for row in rows)
    plot_dose_response(output_dir / "spike_edit_dose_response.png", rows, clean_accuracy)

    x, labels = collect_examples(loaders.test, args.diagnostic_samples)
    recorders = voltage_recorders(model)
    diagnostic_seed = seed + 9_000_000
    clean_diagnostic = diagnostic_forward(model, recorders, x, device, None, diagnostic_seed)
    diagnostic_outputs: dict[str, dict[str, Any]] = {}
    for diagnostic_level in diagnostic_levels:
        diagnostic_dir = output_dir / "diagnostics" / level_key(diagnostic_level)
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        runs = {
            "clean": clean_diagnostic,
            "deletion": diagnostic_forward(
                model, recorders, x, device,
                TemporalPerturbation(
                    scoped_operation("spike_deletion", args.edit_scope), diagnostic_level,
                    layer=args.perturb_layer,
                    exclude_layer=args.exclude_perturb_layer,
                ), diagnostic_seed,
            ),
            "insertion": diagnostic_forward(
                model, recorders, x, device,
                TemporalPerturbation(
                    scoped_operation("spike_insertion", args.edit_scope), diagnostic_level,
                    layer=args.perturb_layer,
                    exclude_layer=args.exclude_perturb_layer,
                ), diagnostic_seed,
            ),
        }
        activity = activity_rows(runs)
        write_activity(diagnostic_dir, activity, diagnostic_level, args.edit_scope)
        write_budget_audit(
            diagnostic_dir, runs, diagnostic_level, args.edit_scope,
            args.perturb_layer,
            args.exclude_perturb_layer,
        )
        write_diagnostic_predictions(diagnostic_dir, runs, labels)
        deletion_result = next(
            row for row in rows
            if row["operation"] == "spike_deletion"
            and np.isclose(float(row["level"]), diagnostic_level)
        )
        insertion_result = next(
            row for row in rows
            if row["operation"] == "spike_insertion"
            and np.isclose(float(row["level"]), diagnostic_level)
        )
        write_per_class_accuracy(
            diagnostic_dir,
            clean,
            deletion_result,
            insertion_result,
            diagnostic_level,
            args.edit_scope,
        )
        voltage_files = write_voltage(
            diagnostic_dir, runs, labels, args.voltage_neurons, diagnostic_level,
            args.edit_scope,
        )
        spike_files = write_spike_difference(
            diagnostic_dir, runs, labels, args.voltage_neurons, diagnostic_level,
            args.edit_scope,
        )
        # Keep the standard all-layer analysis above unchanged.  These extra
        # forwards isolate one source layer at a time so a change in the next
        # layer's pre-edit spike state is directly attributable to that source
        # perturbation, including for networks deeper than two hidden layers.
        layer_order = [name for name, _ in recorders]
        targeted_runs: dict[str, dict[str, dict[str, Any]]] = {
            "deletion": {},
            "insertion": {},
        }
        for condition, operation in (
            ("deletion", "spike_deletion"),
            ("insertion", "spike_insertion"),
        ):
            for source_layer in layer_order[:-1]:
                targeted_runs[condition][source_layer] = diagnostic_forward(
                    model,
                    recorders,
                    x,
                    device,
                    TemporalPerturbation(
                        scoped_operation(operation, args.edit_scope),
                        diagnostic_level,
                        layer=source_layer,
                    ),
                    diagnostic_seed,
                )
        next_layer_summary, next_layer_plot = write_next_layer_spike_state(
            diagnostic_dir,
            clean_diagnostic,
            targeted_runs,
            layer_order,
            diagnostic_level,
        )
        diagnostic_outputs[level_key(diagnostic_level)] = {
            "level": diagnostic_level,
            "directory": str(diagnostic_dir.relative_to(output_dir)),
            "voltage_files": voltage_files,
            "spike_files": spike_files,
            "next_layer_summary": next_layer_summary,
            "next_layer_plot": next_layer_plot,
        }
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "experiment": args.experiment_name or config_path.stem,
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "hidden_width": args.hidden_width,
        "hidden_depth": args.hidden_depth,
        "device": str(device),
        "levels": levels,
        "repeats": args.repeats,
        "diagnostic_level": diagnostic_levels[0],
        "diagnostic_levels": diagnostic_levels,
        "diagnostic_samples": int(labels.numel()),
        "clean_accuracy": clean_accuracy,
        "checkpoint_temporal_loss": temporal_loss,
        "edit_scope": args.edit_scope,
        "perturb_layer": args.perturb_layer or "all",
        "excluded_perturb_layer": args.exclude_perturb_layer,
        "paired_repeat_seeds": True,
        "edit_budget": (
            "round(p * existing spike count), independently per sample, timestep, and hidden layer"
            if args.edit_scope == "timestep"
            else "round(p * existing spike count), independently per sample and hidden layer"
        ),
        "next_layer_diagnostic": (
            "Each source hidden layer is perturbed in an isolated diagnostic forward pass; "
            "the next layer's clean and perturbed pre-edit output spike states are compared "
            "at the same edited sample-timesteps."
        ),
        "diagnostic_outputs": diagnostic_outputs,
    }
    (output_dir / "spike_edit_analysis.json").write_text(json.dumps({"metadata": metadata, "results": rows}, indent=2), encoding="utf-8")
    report = [
        f"# Spike insertion/deletion analysis: {metadata['experiment']}", "",
        f"Clean accuracy: `{clean_accuracy:.4f}`", "",
        f"Edit scope: `{args.edit_scope}`. Insertion and deletion use the same probability grid, "
        "exact event-relative budgets, and paired repeat seeds.",
        f"Perturbed layer(s): `{args.perturb_layer or 'all'}`; excluded layer: "
        f"`{args.exclude_perturb_layer or 'none'}`.", "",
        f"Activity and voltage diagnostics use p=`{', '.join(f'{level:g}' for level in diagnostic_levels)}` "
        f"on {labels.numel()} fixed test samples.", "",
        "![dose response](spike_edit_dose_response.png)", "",
    ]
    for diagnostic in diagnostic_outputs.values():
        diagnostic_dir = diagnostic["directory"]
        report.extend([
            f"## Diagnostics at p={diagnostic['level']:g}", "",
            f"The realized-count and saturation check is in `{diagnostic_dir}/edit_budget_audit.csv`.", "",
            f"![per-class accuracy]({diagnostic_dir}/per_class_accuracy.png)", "",
            f"![active neurons over time]({diagnostic_dir}/active_neurons_over_time.png)", "",
            f"[Next-layer immediate spike-state summary]"
            f"({diagnostic_dir}/{diagnostic['next_layer_summary']})", "",
            f"![next-layer immediate spike-state comparison]"
            f"({diagnostic_dir}/{diagnostic['next_layer_plot']})", "",
        ])
        report.extend(
            f"![affected voltage]({diagnostic_dir}/{filename})"
            for filename in diagnostic["voltage_files"]
        )
        report.extend(
            f"![affected spikes]({diagnostic_dir}/{filename})"
            for filename in diagnostic["spike_files"]
        )
    (output_dir / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    model.set_perturbation(None)
    print(f"wrote focused spike-edit analysis to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
