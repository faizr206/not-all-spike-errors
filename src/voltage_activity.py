from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def class_names(dataset_name: str, num_classes: int) -> list[str]:
    if dataset_name.lower() in {"cifar10", "cifar10-dvs", "cifar10dvs"}:
        return CIFAR10_CLASSES
    return [f"class {idx}" for idx in range(num_classes)]


def voltage_recorders(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    recorders: list[tuple[str, torch.nn.Module]] = []
    if hasattr(model, "features"):
        spike_idx = 0
        for layer in model.features:
            neuron = getattr(layer, "neuron", None)
            if neuron is not None:
                recorders.append((f"conv{spike_idx}", neuron))
                spike_idx += 1
        classifier = getattr(model, "classifier", None)
        classifier_neuron = getattr(classifier, "neuron", None)
        if classifier_neuron is not None:
            recorders.append(("classifier", classifier_neuron))
    if hasattr(model, "layers"):
        for idx, layer in enumerate(model.layers):
            neuron = getattr(layer, "neuron", None)
            if neuron is not None:
                recorders.append((f"hidden{idx}", neuron))
    return recorders


def generate_voltage_shuffle_activity_plots(
    output_dir: Path,
    cfg: dict,
    model: torch.nn.Module,
    loader,
    device: torch.device,
    num_classes: int,
) -> list[str]:
    plot_cfg = cfg.get("eval", {}).get("voltage_activity", {})
    if plot_cfg is False or not bool(plot_cfg.get("enabled", True)):
        return []

    recorders = voltage_recorders(model)
    if not recorders:
        return []

    available_layers = [name for name, _ in recorders]
    selected_layers = _selected_layers(plot_cfg.get("layers", "all"), available_layers)
    if not selected_layers:
        return []

    samples = int(plot_cfg.get("samples", min(int(cfg.get("eval", {}).get("shuffle_examples", 4)), 4)))
    neurons = int(plot_cfg.get("neurons", 6))
    x, y = _pick_samples(model, loader, device, samples)
    clean_pred, clean_activity, clean_forward = _run_with_activity(model, recorders, x, device, shuffle=False)
    shuffled_pred, shuffled_activity, shuffled_forward = _run_with_activity(model, recorders, x, device, shuffle=True)
    model.set_shuffle(False)

    dataset_name = str(cfg.get("dataset", {}).get("name", "dataset")).lower()
    neuron_type = str(cfg.get("model", {}).get("neuron", {}).get("type", "neuron")).lower()
    run_label = f"{dataset_name} {neuron_type}"
    names = class_names(dataset_name, num_classes)
    written: list[str] = []
    for layer_name in selected_layers:
        if layer_name not in clean_activity or layer_name not in shuffled_activity:
            continue
        if layer_name not in clean_forward or layer_name not in shuffled_forward:
            continue
        clean_inputs, clean_voltage, clean_spikes = clean_activity[layer_name]
        shuffled_inputs, shuffled_voltage, shuffled_spikes = shuffled_activity[layer_name]
        filename = f"voltage_shuffle_activity_{layer_name}.png"
        _plot_layer_voltage(
            output_dir / filename,
            layer_name,
            clean_inputs,
            shuffled_inputs,
            clean_voltage,
            shuffled_voltage,
            clean_spikes,
            shuffled_spikes,
            clean_forward[layer_name],
            shuffled_forward[layer_name],
            y,
            clean_pred,
            shuffled_pred,
            names,
            neurons,
            run_label,
        )
        written.append(filename)
    return written


def _selected_layers(requested_layers: object, available_layers: list[str]) -> list[str]:
    if requested_layers is None or requested_layers == "all":
        return available_layers
    if isinstance(requested_layers, str):
        requested = [name.strip() for name in requested_layers.split(",") if name.strip()]
    elif isinstance(requested_layers, Iterable):
        requested = [str(name).strip() for name in requested_layers if str(name).strip()]
    else:
        raise ValueError(f"Unsupported voltage_activity.layers value: {requested_layers!r}")
    missing = sorted(set(requested) - set(available_layers))
    if missing:
        raise ValueError(f"Unknown voltage activity layer(s): {missing}. Available: {available_layers}")
    return requested


def _set_recording(recorders: list[tuple[str, torch.nn.Module]], enabled: bool) -> None:
    for _, module in recorders:
        module.record_voltage = enabled
        module.input_trace = None
        module.voltage_trace = None
        module.spike_trace = None


def _collect_activity(recorders: list[tuple[str, torch.nn.Module]]) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    traces = {}
    for name, module in recorders:
        inputs = getattr(module, "input_trace", None)
        voltage = getattr(module, "voltage_trace", None)
        spikes = getattr(module, "spike_trace", None)
        if inputs is not None and voltage is not None and spikes is not None:
            traces[name] = (inputs, voltage, spikes)
    return traces


@torch.no_grad()
def _pick_samples(model: torch.nn.Module, loader, device: torch.device, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    selected_x = []
    selected_y = []
    seen = set()
    model.eval()
    model.set_shuffle(False)
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        pred = logits.argmax(dim=1).cpu()
        for idx, class_id in enumerate(pred.tolist()):
            if class_id in seen:
                continue
            seen.add(class_id)
            selected_x.append(x[idx].cpu())
            selected_y.append(y[idx].cpu())
            if len(selected_x) >= count:
                return torch.stack(selected_x), torch.stack(selected_y)
    if not selected_x:
        raise RuntimeError("Could not find any samples for voltage activity plots")
    return torch.stack(selected_x), torch.stack(selected_y)


@torch.no_grad()
def _run_with_activity(
    model: torch.nn.Module,
    recorders: list[tuple[str, torch.nn.Module]],
    x: torch.Tensor,
    device: torch.device,
    shuffle: bool,
) -> tuple[torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], dict[str, torch.Tensor]]:
    model.eval()
    model.set_shuffle(shuffle)
    _set_recording(recorders, True)
    logits, stats = model(x.to(device, non_blocking=True), return_stats=True, capture_example=True)
    traces = _collect_activity(recorders)
    _set_recording(recorders, False)
    sent_forward = {}
    for layer_name, (_, forwarded) in (stats.layer_examples or {}).items():
        sent_forward[layer_name] = forwarded
    return logits.argmax(dim=1).cpu(), traces, sent_forward


def _format_class(class_id: int, names: list[str]) -> str:
    if class_id < len(names):
        return f"{names[class_id]} ({class_id})"
    return f"class {class_id}"


def _select_neurons(
    clean: np.ndarray,
    shuffled: np.ndarray,
    clean_spikes: np.ndarray,
    shuffled_spikes: np.ndarray,
    clean_forward: np.ndarray,
    shuffled_forward: np.ndarray,
    count: int,
) -> np.ndarray:
    combined = np.concatenate([clean, shuffled], axis=0)
    voltage_score = combined.std(axis=0) + 0.25 * np.ptp(combined, axis=0) + 1e-6 * np.abs(combined).max(axis=0)
    clean_activity = clean_spikes.sum(axis=0) + clean_forward.sum(axis=0)
    shuffled_activity = shuffled_spikes.sum(axis=0) + shuffled_forward.sum(axis=0)
    shared_activity = np.minimum(clean_activity, shuffled_activity)
    total_activity = clean_activity + shuffled_activity
    score = voltage_score + 2.0 * shared_activity + 0.25 * total_activity
    selected = np.argsort(-score)[:count]
    if selected.size == 0:
        selected = np.arange(min(count, clean.shape[1]))
    return selected


def _plot_layer_voltage(
    output_path: Path,
    layer_name: str,
    clean_inputs: torch.Tensor,
    shuffled_inputs: torch.Tensor,
    clean_trace: torch.Tensor,
    shuffled_trace: torch.Tensor,
    clean_spikes: torch.Tensor,
    shuffled_spikes: torch.Tensor,
    clean_forward_spikes: torch.Tensor,
    shuffled_forward_spikes: torch.Tensor,
    labels: torch.Tensor,
    clean_pred: torch.Tensor,
    shuffled_pred: torch.Tensor,
    names: list[str],
    max_neurons: int,
    run_label: str,
) -> None:
    clean_input_flat = clean_inputs.reshape(clean_inputs.shape[0], clean_inputs.shape[1], -1).numpy()
    shuffled_input_flat = shuffled_inputs.reshape(shuffled_inputs.shape[0], shuffled_inputs.shape[1], -1).numpy()
    clean_flat = clean_trace.reshape(clean_trace.shape[0], clean_trace.shape[1], -1).numpy()
    shuffled_flat = shuffled_trace.reshape(shuffled_trace.shape[0], shuffled_trace.shape[1], -1).numpy()
    clean_spike_flat = clean_spikes.reshape(clean_spikes.shape[0], clean_spikes.shape[1], -1).numpy()
    shuffled_spike_flat = shuffled_spikes.reshape(shuffled_spikes.shape[0], shuffled_spikes.shape[1], -1).numpy()
    clean_forward_flat = clean_forward_spikes.reshape(clean_forward_spikes.shape[0], clean_forward_spikes.shape[1], -1).numpy()
    shuffled_forward_flat = shuffled_forward_spikes.reshape(
        shuffled_forward_spikes.shape[0], shuffled_forward_spikes.shape[1], -1
    ).numpy()
    sample_count = min(clean_flat.shape[1], shuffled_flat.shape[1], labels.numel())
    fig, axes = plt.subplots(sample_count, 2, figsize=(13, max(3.0, 2.35 * sample_count)), sharex=True)
    if sample_count == 1:
        axes = np.array([axes])
    colors = plt.cm.tab10(np.linspace(0, 1, max_neurons))
    time = np.arange(clean_flat.shape[0])

    for sample_idx in range(sample_count):
        clean_sample = clean_flat[:, sample_idx]
        shuffled_sample = shuffled_flat[:, sample_idx]
        clean_spike_sample = clean_spike_flat[:, sample_idx]
        shuffled_spike_sample = shuffled_spike_flat[:, sample_idx]
        clean_forward_sample = clean_forward_flat[:, sample_idx]
        shuffled_forward_sample = shuffled_forward_flat[:, sample_idx]
        neurons = _select_neurons(
            clean_sample,
            shuffled_sample,
            clean_spike_sample,
            shuffled_spike_sample,
            clean_forward_sample,
            shuffled_forward_sample,
            max_neurons,
        )
        y_min = min(clean_sample[:, neurons].min(), shuffled_sample[:, neurons].min())
        y_max = max(clean_sample[:, neurons].max(), shuffled_sample[:, neurons].max())
        pad = max(1e-4, 0.08 * (y_max - y_min + 1e-4))
        true_id = int(labels[sample_idx])
        clean_id = int(clean_pred[sample_idx])
        shuffled_id = int(shuffled_pred[sample_idx])
        title = (
            f"true: {_format_class(true_id, names)} | "
            f"clean pred: {_format_class(clean_id, names)} | "
            f"shuffled pred: {_format_class(shuffled_id, names)}"
        )
        for col, (arr, mode) in enumerate([(clean_sample, "clean"), (shuffled_sample, "shuffled")]):
            ax = axes[sample_idx, col]
            input_arr = clean_input_flat[:, sample_idx] if mode == "clean" else shuffled_input_flat[:, sample_idx]
            spike_arr = clean_spike_sample if mode == "clean" else shuffled_spike_sample
            forward_arr = clean_forward_sample if mode == "clean" else shuffled_forward_sample
            for line_idx, neuron_idx in enumerate(neurons):
                ax.plot(time, arr[:, neuron_idx], lw=0.9, color=colors[line_idx], label=f"n{int(neuron_idx)}")
                ax.plot(time, input_arr[:, neuron_idx], lw=0.7, ls="--", color=colors[line_idx], alpha=0.45)
                spike_times = np.where(spike_arr[:, neuron_idx] > 0)[0]
                if spike_times.size:
                    ax.scatter(
                        spike_times,
                        arr[spike_times, neuron_idx],
                        s=22,
                        marker="o",
                        facecolors="none",
                        edgecolors=colors[line_idx],
                        linewidths=0.9,
                    )
                forward_times = np.where(forward_arr[:, neuron_idx] > 0)[0]
                if forward_times.size:
                    ax.scatter(
                        forward_times,
                        arr[forward_times, neuron_idx],
                        s=22,
                        marker="x",
                        color=colors[line_idx],
                        linewidths=0.9,
                    )
            ax.set_ylim(y_min - pad, y_max + pad)
            ax.grid(True, axis="x", alpha=0.18)
            ax.grid(True, axis="y", alpha=0.12)
            ax.set_title(f"{mode} - sample {sample_idx}", fontsize=9, loc="left")
            if col == 0:
                ax.set_ylabel("membrane voltage")
                ax.text(0.0, 1.18, title, transform=ax.transAxes, fontsize=8, va="bottom")
            if sample_idx == 0 and col == 1:
                ax.legend(loc="upper right", fontsize=6, ncol=2, frameon=False)
            if sample_idx == 0 and col == 0:
                output_handle = ax.scatter([], [], s=22, marker="o", facecolors="none", edgecolors="#111111")
                forward_handle = ax.scatter([], [], s=22, marker="x", color="#111111")
                input_handle = ax.plot([], [], lw=0.7, ls="--", color="#111111", alpha=0.6)[0]
                ax.legend(
                    [input_handle, output_handle, forward_handle],
                    ["input current", "output spike", "post-shuffle output"],
                    loc="upper right",
                    fontsize=6,
                    frameon=False,
                )
    axes[-1, 0].set_xlabel("timestep")
    axes[-1, 1].set_xlabel("timestep")
    fig.suptitle(
        f"{run_label} - membrane voltage before/after spike shuffle: {layer_name} "
        "(dashed = input current, o = output spike, x = post-shuffle output)",
        y=0.998,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=170)
    plt.close()
