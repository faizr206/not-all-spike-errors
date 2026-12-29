from __future__ import annotations

import csv
import gzip
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib
import numpy as np
import torch
from torch import nn

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .voltage_activity import voltage_recorders


LIF_MARGIN_EDGES = np.asarray([-np.inf, -1.0, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 1.0, np.inf])
SHIFT_FIELDS = [
    "sample", "success", "label", "clean_pred", "adv_pred", "source_time",
    "target_time", "shift", "input_index", "spike_value",
]
HISTOGRAM_FIELDS = [
    "sample", "layer", "neuron_type", "metric", "condition", "bin", "bin_left",
    "bin_right", "count", "exposure", "success", "mean_amplitude", "mean_abs_current_change",
]
TRACE_FIELDS = [
    "sample", "layer", "neuron", "timestep", "arrival", "success",
    "clean_input", "adv_input", "clean_pre_real", "adv_pre_real",
    "clean_pre_imag", "adv_pre_imag", "clean_post_real", "adv_post_real",
    "clean_post_imag", "adv_post_imag", "clean_pre_amplitude", "adv_pre_amplitude",
    "clean_post_amplitude", "adv_post_amplitude", "clean_pre_phase", "adv_pre_phase",
    "clean_post_phase", "adv_post_phase", "clean_threshold_margin", "adv_threshold_margin",
    "clean_adaptation", "adv_adaptation", "clean_effective_threshold", "adv_effective_threshold",
    "clean_spike", "adv_spike",
]


@dataclass(frozen=True)
class RetimingActivityConfig:
    output_dir: Path
    layers: str | Iterable[str] = "all"
    successful_samples: int = 4
    neurons: int = 6
    phase_bins: int = 12
    current_atol: float = 1e-6
    bootstrap_samples: int = 1000
    seed: int = 0
    resume: bool = True


@dataclass(frozen=True)
class ActivityTrace:
    input: torch.Tensor
    pre_real: torch.Tensor
    post_real: torch.Tensor
    spikes: torch.Tensor
    pre_imag: torch.Tensor | None
    post_imag: torch.Tensor | None
    adaptation: torch.Tensor | None
    threshold: float
    kind: str


class RetimingActivityRecorder:
    def __init__(self, model: nn.Module, config: RetimingActivityConfig, metadata: dict[str, Any]) -> None:
        self.model = model
        self.config = config
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        available = voltage_recorders(model)
        requested = _selected_layers(config.layers, [name for name, _ in available])
        self.recorders = [(name, module) for name, module in available if name in requested]
        if not self.recorders:
            raise ValueError("No spiking layers were selected for retiming activity recording")
        metadata_path = self.output_dir / "metadata.json"
        previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        self.metadata = {
            "schema_version": 1,
            "complete": False,
            "phase_definition": "native atan2(imaginary, real); unavailable for LIF and QIF",
            "arrival_definition": "moved-spike destination time and layer input-current change",
            "layers": requested,
            "phase_bins": config.phase_bins,
            "current_atol": config.current_atol,
            "successful_trace_limit": config.successful_samples,
            "neurons_per_layer": config.neurons,
            "bootstrap_samples": config.bootstrap_samples,
            **metadata,
        }
        compatibility_fields = (
            "schema_version", "attack_stem", "layers", "phase_bins", "current_atol",
            "successful_trace_limit", "neurons_per_layer",
        )
        if config.resume and previous_metadata:
            incompatible = [
                field for field in compatibility_fields
                if field in previous_metadata and previous_metadata[field] != self.metadata[field]
            ]
            if incompatible:
                raise ValueError(
                    f"Existing retiming activity settings differ for {incompatible}; use --restart or another activity directory"
                )
        for field in ("processed_attacks", "expected_attacks"):
            if config.resume and field in previous_metadata:
                self.metadata[field] = previous_metadata[field]
        self.shift_rows = _read_csv_gz(self.output_dir / "shifted_spikes.csv.gz") if config.resume else []
        self.histogram_rows = _read_csv(self.output_dir / "arrival_histograms.csv") if config.resume else []
        self.trace_rows = _read_csv_gz(self.output_dir / "successful_traces.csv.gz") if config.resume else []
        if not config.resume:
            for path in self.output_dir.glob("*.png"):
                path.unlink()
        self.processed = {int(row["sample"]) for row in self.histogram_rows}
        self.detailed_samples = sorted({int(row["sample"]) for row in self.trace_rows})
        previously_complete = config.resume and bool(previous_metadata.get("complete"))
        expected = int(previous_metadata.get("expected_attacks", -1))
        self._write_metadata(previously_complete and expected >= 0 and len(self.processed) >= expected)

    def needs_sample(self, sample: int) -> bool:
        return int(sample) not in self.processed

    def record(
        self,
        sample_index: int,
        clean: torch.Tensor,
        adversarial: torch.Tensor,
        displacement: torch.Tensor,
        *,
        label: int,
        clean_pred: int,
        adv_pred: int,
        success: bool,
    ) -> None:
        if not self.needs_sample(sample_index):
            return
        moved, arrival_times = _shifted_spike_rows(
            sample_index, clean, displacement, label, clean_pred, adv_pred, success
        )
        self.shift_rows.extend(moved)
        clean_activity = self._run(clean)
        adv_activity = self._run(adversarial)
        for layer_name, _ in self.recorders:
            clean_trace = clean_activity[layer_name]
            adv_trace = adv_activity[layer_name]
            self.histogram_rows.extend(
                _histogram_rows(sample_index, layer_name, clean_trace, adv_trace, arrival_times, success, self.config)
            )
            if success and len(self.detailed_samples) < self.config.successful_samples:
                self.trace_rows.extend(
                    _trace_rows(sample_index, layer_name, clean_trace, adv_trace, arrival_times, success, self.config)
                )
        if success and sample_index not in self.detailed_samples and any(
            int(row["sample"]) == sample_index for row in self.trace_rows
        ):
            self.detailed_samples.append(sample_index)
        self.processed.add(sample_index)
        self._flush()

    def finalize(self, attacked: int) -> list[str]:
        self._flush()
        plot_files = _write_aggregate_plots(self.output_dir, self.histogram_rows, self.config)
        plot_files.extend(_write_trace_plots(self.output_dir, self.trace_rows))
        _write_report(self.output_dir / "activity_report.md", self.metadata, plot_files)
        self.metadata["processed_attacks"] = len(self.processed)
        self.metadata["expected_attacks"] = int(attacked)
        self._write_metadata(len(self.processed) >= int(attacked))
        return ["shifted_spikes.csv.gz", "arrival_histograms.csv", "successful_traces.csv.gz", *plot_files]

    def is_complete(self, attacked: int) -> bool:
        return len(self.processed) >= int(attacked)

    @torch.no_grad()
    def _run(self, x: torch.Tensor) -> dict[str, ActivityTrace]:
        _set_recording(self.recorders, True)
        try:
            self.model(x)
            return _collect_activity(self.recorders)
        finally:
            _set_recording(self.recorders, False)

    def _flush(self) -> None:
        _write_csv_gz(self.output_dir / "shifted_spikes.csv.gz", self.shift_rows, SHIFT_FIELDS)
        _write_csv(self.output_dir / "arrival_histograms.csv", self.histogram_rows, HISTOGRAM_FIELDS)
        _write_csv_gz(self.output_dir / "successful_traces.csv.gz", self.trace_rows, TRACE_FIELDS)

    def _write_metadata(self, complete: bool) -> None:
        self.metadata["complete"] = bool(complete)
        _write_json(self.output_dir / "metadata.json", self.metadata)


def _selected_layers(requested: str | Iterable[str], available: list[str]) -> list[str]:
    if requested == "all":
        return available
    names = [part.strip() for part in requested.split(",")] if isinstance(requested, str) else [str(v) for v in requested]
    names = [name for name in names if name]
    missing = sorted(set(names) - set(available))
    if missing:
        raise ValueError(f"Unknown activity layers {missing}; available layers: {available}")
    return names


def _set_recording(recorders: list[tuple[str, nn.Module]], enabled: bool) -> None:
    fields = (
        "input_trace", "voltage_trace", "spike_trace", "state_pre_real_trace",
        "state_pre_imag_trace", "state_post_real_trace", "state_post_imag_trace", "adaptation_trace",
    )
    for _, module in recorders:
        module.record_voltage = enabled
        for field in fields:
            setattr(module, field, None)


def _collect_activity(recorders: list[tuple[str, nn.Module]]) -> dict[str, ActivityTrace]:
    traces: dict[str, ActivityTrace] = {}
    for name, module in recorders:
        required = [module.input_trace, module.state_pre_real_trace, module.state_post_real_trace, module.spike_trace]
        if any(value is None for value in required):
            raise RuntimeError(f"Neuron layer {name!r} did not produce complete activity traces")
        cfg = module.cfg
        kind = str(cfg.kind).lower()
        traces[name] = ActivityTrace(
            input=module.input_trace,
            pre_real=module.state_pre_real_trace,
            post_real=module.state_post_real_trace,
            spikes=module.spike_trace,
            pre_imag=module.state_pre_imag_trace,
            post_imag=module.state_post_imag_trace,
            adaptation=module.adaptation_trace,
            threshold=float(cfg.threshold),
            kind="lif" if kind == "lif" else ("rf" if kind in {"rf", "resonate_fire", "resonate-and-fire"} else "brf"),
        )
    return traces


def _shifted_spike_rows(
    sample: int,
    clean: torch.Tensor,
    displacement: torch.Tensor,
    label: int,
    clean_pred: int,
    adv_pred: int,
    success: bool,
) -> tuple[list[dict[str, Any]], list[int]]:
    t_steps = displacement.shape[0]
    clean_tm = clean if clean.shape[0] == t_steps else clean.transpose(0, 1)
    values = clean_tm.reshape(t_steps, -1).detach().cpu()
    shifts = displacement.reshape(t_steps, -1).detach().cpu()
    source_t, input_index = torch.nonzero(shifts != 0, as_tuple=True)
    rows = []
    arrivals = []
    for src, index in zip(source_t.tolist(), input_index.tolist()):
        shift = int(shifts[src, index])
        target = src + shift
        arrivals.append(target)
        rows.append({
            "sample": sample, "success": int(success), "label": label,
            "clean_pred": clean_pred, "adv_pred": adv_pred, "source_time": src,
            "target_time": target, "shift": shift, "input_index": index,
            "spike_value": float(values[src, index]),
        })
    return rows, sorted(set(arrivals))


def _flatten(trace: torch.Tensor) -> torch.Tensor:
    return trace[:, 0].reshape(trace.shape[0], -1).float()


def _histogram_rows(
    sample: int,
    layer: str,
    clean: ActivityTrace,
    adv: ActivityTrace,
    arrival_times: list[int],
    success: bool,
    config: RetimingActivityConfig,
) -> list[dict[str, Any]]:
    clean_input, adv_input = _flatten(clean.input), _flatten(adv.input)
    affected_values: dict[str, list[np.ndarray]] = {"clean": [], "adversarial": []}
    affected_amplitude: dict[str, list[np.ndarray]] = {"clean": [], "adversarial": []}
    affected_change: list[np.ndarray] = []
    for timestep in arrival_times:
        if not 0 <= timestep < clean_input.shape[0]:
            continue
        changed = (adv_input[timestep] - clean_input[timestep]).abs() > config.current_atol
        if not changed.any():
            continue
        affected_change.append((adv_input[timestep, changed] - clean_input[timestep, changed]).abs().numpy())
        for condition, trace in (("clean", clean), ("adversarial", adv)):
            real = _flatten(trace.pre_real)[timestep, changed]
            if trace.pre_imag is None:
                value = (real - trace.threshold) / max(abs(trace.threshold), 1e-8)
                amplitude = real.abs()
            else:
                imag = _flatten(trace.pre_imag)[timestep, changed]
                value = torch.atan2(imag, real)
                amplitude = torch.sqrt(real.square() + imag.square())
            affected_values[condition].append(value.numpy())
            affected_amplitude[condition].append(amplitude.numpy())

    edges = np.linspace(-math.pi, math.pi, config.phase_bins + 1) if clean.pre_imag is not None else LIF_MARGIN_EDGES
    metric = "phase" if clean.pre_imag is not None else "threshold_margin"
    changes = np.concatenate(affected_change) if affected_change else np.asarray([], dtype=np.float32)
    rows: list[dict[str, Any]] = []
    for condition in ("clean", "adversarial"):
        values = np.concatenate(affected_values[condition]) if affected_values[condition] else np.asarray([], dtype=np.float32)
        amplitudes = np.concatenate(affected_amplitude[condition]) if affected_amplitude[condition] else np.asarray([], dtype=np.float32)
        bins = np.digitize(values, edges[1:-1], right=False)
        total = max(values.size, 1)
        for bin_index in range(len(edges) - 1):
            selected = bins == bin_index
            rows.append({
                "sample": sample, "layer": layer, "neuron_type": clean.kind,
                "metric": metric, "condition": condition, "bin": bin_index,
                "bin_left": float(edges[bin_index]), "bin_right": float(edges[bin_index + 1]),
                "count": int(selected.sum()), "exposure": float(selected.sum() / total),
                "success": int(success),
                "mean_amplitude": float(amplitudes[selected].mean()) if selected.any() else "",
                "mean_abs_current_change": float(changes.mean()) if changes.size else "",
            })
    return rows


def _trace_rows(
    sample: int,
    layer: str,
    clean: ActivityTrace,
    adv: ActivityTrace,
    arrival_times: list[int],
    success: bool,
    config: RetimingActivityConfig,
) -> list[dict[str, Any]]:
    tensors = {name: _flatten(value) if value is not None else None for name, value in {
        "clean_input": clean.input, "adv_input": adv.input,
        "clean_pre_real": clean.pre_real, "adv_pre_real": adv.pre_real,
        "clean_pre_imag": clean.pre_imag, "adv_pre_imag": adv.pre_imag,
        "clean_post_real": clean.post_real, "adv_post_real": adv.post_real,
        "clean_post_imag": clean.post_imag, "adv_post_imag": adv.post_imag,
        "clean_adaptation": clean.adaptation, "adv_adaptation": adv.adaptation,
        "clean_spike": clean.spikes, "adv_spike": adv.spikes,
    }.items()}
    score = (tensors["adv_input"] - tensors["clean_input"]).abs().sum(0)
    score += (tensors["adv_post_real"] - tensors["clean_post_real"]).abs().sum(0)
    if tensors["clean_post_imag"] is not None:
        score += (tensors["adv_post_imag"] - tensors["clean_post_imag"]).abs().sum(0)
    selected = torch.argsort(score, descending=True)[: min(config.neurons, score.numel())].tolist()
    arrival_set = set(arrival_times)
    rows: list[dict[str, Any]] = []
    for neuron in selected:
        for timestep in range(clean.input.shape[0]):
            row: dict[str, Any] = {
                "sample": sample, "layer": layer, "neuron": neuron, "timestep": timestep,
                "arrival": int(timestep in arrival_set and abs(float(tensors["adv_input"][timestep, neuron] - tensors["clean_input"][timestep, neuron])) > config.current_atol),
                "success": int(success),
            }
            for name, tensor in tensors.items():
                row[name] = "" if tensor is None else float(tensor[timestep, neuron])
            for condition in ("clean", "adv"):
                pre_real = float(tensors[f"{condition}_pre_real"][timestep, neuron])
                post_real = float(tensors[f"{condition}_post_real"][timestep, neuron])
                pre_imag_tensor = tensors[f"{condition}_pre_imag"]
                post_imag_tensor = tensors[f"{condition}_post_imag"]
                if pre_imag_tensor is None:
                    row[f"{condition}_pre_amplitude"] = abs(pre_real)
                    row[f"{condition}_post_amplitude"] = abs(post_real)
                    row[f"{condition}_pre_phase"] = ""
                    row[f"{condition}_post_phase"] = ""
                    row[f"{condition}_threshold_margin"] = (pre_real - clean.threshold) / max(abs(clean.threshold), 1e-8)
                else:
                    pre_imag = float(pre_imag_tensor[timestep, neuron])
                    post_imag = float(post_imag_tensor[timestep, neuron])
                    row[f"{condition}_pre_amplitude"] = math.hypot(pre_real, pre_imag)
                    row[f"{condition}_post_amplitude"] = math.hypot(post_real, post_imag)
                    row[f"{condition}_pre_phase"] = math.atan2(pre_imag, pre_real)
                    row[f"{condition}_post_phase"] = math.atan2(post_imag, post_real)
                    row[f"{condition}_threshold_margin"] = ""
                adaptation = tensors[f"{condition}_adaptation"]
                row[f"{condition}_effective_threshold"] = clean.threshold + (
                    float(adaptation[timestep, neuron]) if adaptation is not None else 0.0
                )
            rows.append(row)
    return rows


def _write_aggregate_plots(output_dir: Path, rows: list[dict[str, Any]], config: RetimingActivityConfig) -> list[str]:
    files: list[str] = []
    layers = sorted({str(row["layer"]) for row in rows})
    for layer in layers:
        subset = [row for row in rows if row["layer"] == layer and row["condition"] == "adversarial"]
        if not subset:
            continue
        metric = str(subset[0]["metric"])
        bins = sorted({int(row["bin"]) for row in subset})
        rates, lower, upper, counts, centers = [], [], [], [], []
        rng = np.random.default_rng(config.seed)
        samples = sorted({int(row["sample"]) for row in subset})
        by_sample_bin = {(int(row["sample"]), int(row["bin"])): row for row in subset}
        for bin_index in bins:
            exposures = np.asarray([float(by_sample_bin[(sample, bin_index)]["exposure"]) for sample in samples])
            outcomes = np.asarray([float(by_sample_bin[(sample, bin_index)]["success"]) for sample in samples])
            denom = exposures.sum()
            rate = float((exposures * outcomes).sum() / denom) if denom > 0 else np.nan
            bootstrap = []
            if denom > 0 and len(samples) > 1:
                for _ in range(config.bootstrap_samples):
                    indices = rng.integers(0, len(samples), len(samples))
                    weight = exposures[indices]
                    if weight.sum() > 0:
                        bootstrap.append(float((weight * outcomes[indices]).sum() / weight.sum()))
            rates.append(rate)
            lower.append(float(np.quantile(bootstrap, 0.025)) if bootstrap else np.nan)
            upper.append(float(np.quantile(bootstrap, 0.975)) if bootstrap else np.nan)
            counts.append(sum(int(by_sample_bin[(sample, bin_index)]["count"]) for sample in samples))
            first = by_sample_bin[(samples[0], bin_index)]
            left, right = float(first["bin_left"]), float(first["bin_right"])
            centers.append((left + right) / 2 if np.isfinite(left + right) else float(bin_index))
        filename = f"success_by_{metric}_{layer}.png"
        fig, (ax, count_ax) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        x = np.arange(len(bins))
        ax.plot(x, rates, marker="o", color="#2563eb", label="weighted success rate")
        ax.fill_between(x, lower, upper, color="#93c5fd", alpha=0.45, label="95% sample bootstrap CI")
        ax.set_ylim(0, 1)
        ax.set_ylabel("attack success rate")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        count_ax.bar(x, counts, color="#4b5563")
        count_ax.set_ylabel("arrivals")
        count_ax.set_xlabel("phase (radians)" if metric == "phase" else "pre-arrival threshold margin")
        if metric == "phase":
            labels = [f"{center:.2f}" for center in centers]
        else:
            labels = []
            for bin_index in bins:
                first = by_sample_bin[(samples[0], bin_index)]
                left, right = float(first["bin_left"]), float(first["bin_right"])
                left_label = "-inf" if np.isneginf(left) else f"{left:g}"
                right_label = "inf" if np.isposinf(right) else f"{right:g}"
                labels.append(f"[{left_label}, {right_label})")
        count_ax.set_xticks(x, labels, rotation=30, ha="right")
        fig.suptitle(f"Retiming success versus {metric.replace('_', ' ')}: {layer}")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=170)
        plt.close(fig)
        files.append(filename)
    return files


def _write_trace_plots(output_dir: Path, rows: list[dict[str, Any]]) -> list[str]:
    files: list[str] = []
    groups = sorted({(int(row["sample"]), str(row["layer"])) for row in rows})
    for sample, layer in groups:
        group = [row for row in rows if int(row["sample"]) == sample and row["layer"] == layer]
        if not group:
            continue
        neurons = sorted({int(row["neuron"]) for row in group})
        has_phase = any(row["adv_pre_phase"] not in {"", None} for row in group)
        panel_names = ["post_real", "post_amplitude", "input"] + (["post_imag", "pre_phase", "complex"] if has_phase else ["threshold_margin"])
        fig, axes = plt.subplots(2, math.ceil(len(panel_names) / 2), figsize=(14, 7))
        axes_flat = np.asarray(axes).reshape(-1)
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(neurons), 1)))
        for neuron_index, neuron in enumerate(neurons):
            neuron_rows = sorted((row for row in group if int(row["neuron"]) == neuron), key=lambda row: int(row["timestep"]))
            time = np.asarray([int(row["timestep"]) for row in neuron_rows])
            color = colors[neuron_index]
            for ax, panel in zip(axes_flat, panel_names):
                if panel == "complex":
                    ax.plot([float(row["clean_post_real"]) for row in neuron_rows], [float(row["clean_post_imag"]) for row in neuron_rows], color=color, alpha=0.45)
                    ax.plot([float(row["adv_post_real"]) for row in neuron_rows], [float(row["adv_post_imag"]) for row in neuron_rows], color=color, ls="--")
                    continue
                clean_key = "clean_threshold_margin" if panel == "threshold_margin" else f"clean_{panel}"
                adv_key = "adv_threshold_margin" if panel == "threshold_margin" else f"adv_{panel}"
                ax.plot(time, [float(row[clean_key]) for row in neuron_rows], color=color, alpha=0.45)
                ax.plot(time, [float(row[adv_key]) for row in neuron_rows], color=color, ls="--", label=f"n{neuron}" if panel == panel_names[0] else None)
                if panel == "post_real":
                    clean_spikes = [row for row in neuron_rows if float(row["clean_spike"]) > 0]
                    adv_spikes = [row for row in neuron_rows if float(row["adv_spike"]) > 0]
                    ax.scatter(
                        [int(row["timestep"]) for row in clean_spikes],
                        [float(row["clean_post_real"]) for row in clean_spikes],
                        s=20, facecolors="none", edgecolors=[color],
                    )
                    ax.scatter(
                        [int(row["timestep"]) for row in adv_spikes],
                        [float(row["adv_post_real"]) for row in adv_spikes],
                        s=20, marker="x", color=[color],
                    )
            for row in neuron_rows:
                if int(row["arrival"]):
                    for ax, panel in zip(axes_flat, panel_names):
                        if panel == "complex":
                            continue
                        ax.axvline(int(row["timestep"]), color="#dc2626", lw=0.5, alpha=0.18)
        for ax, panel in zip(axes_flat, panel_names):
            ax.set_title(panel.replace("_", " "))
            ax.grid(True, alpha=0.2)
        for ax in axes_flat[len(panel_names):]:
            ax.set_visible(False)
        axes_flat[0].legend(frameon=False, fontsize=7, ncol=2)
        fig.suptitle(f"Successful retiming sample {sample}, {layer}: clean solid, adversarial dashed, red arrival markers")
        fig.tight_layout()
        filename = f"successful_sample{sample:03d}_{layer}.png"
        fig.savefig(output_dir / filename, dpi=170)
        plt.close(fig)
        files.append(filename)
    return files


def _write_report(path: Path, metadata: dict[str, Any], plot_files: list[str]) -> None:
    lines = [
        "# Retiming Neuron Activity", "",
        f"Neuron type: `{metadata.get('neuron_type', 'unknown')}`", "",
        "RF/BRF phase is the native pre-update oscillator phase `atan2(imaginary, real)`. "
        "LIF and QIF have no native complex phase, so their plots use threshold-relative membrane voltage.", "",
        "Aggregate success curves use sample-normalized arrival exposure; detailed traces are retained only for selected neurons from successful attacks.", "",
        "## Artifacts", "",
        "- `shifted_spikes.csv.gz`", "- `arrival_histograms.csv`", "- `successful_traces.csv.gz`", "- `metadata.json`",
    ]
    lines.extend([f"- ![{filename}]({filename})" for filename in plot_files])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_csv_gz(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = fields or (list(rows[0]) if rows else [])
        if fieldnames:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)


def _write_csv_gz(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as handle:
        fieldnames = fields or (list(rows[0]) if rows else [])
        if fieldnames:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
