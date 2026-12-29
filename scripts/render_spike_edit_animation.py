from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import make_loaders
from src.models import build_model
from src.perturbation import TemporalPerturbation
from src.voltage_activity import voltage_recorders


CONDITIONS = ("clean", "deletion", "insertion")
OPERATIONS = {"deletion": "spike_deletion", "insertion": "spike_insertion"}
CONDITION_TEXT_COLORS = {"clean": "#333333", "deletion": "#1f77b4", "insertion": "#d62728"}

# Spike-map pixels. Blue marks deleted events and red marks inserted events,
# matching the deletion/insertion colors used across the other analyses.
COLOR_BACKGROUND = np.array([0.13, 0.13, 0.15])
COLOR_SPIKE = np.array([0.80, 0.80, 0.80])
COLOR_DELETED = np.array([0.121, 0.466, 0.705])
COLOR_INSERTED = np.array([0.839, 0.153, 0.157])

READOUT_MARKER_EDGE = 1.05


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


def grid_shape(neurons: int) -> tuple[int, int]:
    """Near-square (rows, cols) whose product is exactly ``neurons`` when possible."""

    if neurons <= 1:
        return 1, max(neurons, 1)
    root = math.isqrt(neurons)
    for rows in range(root, 0, -1):
        if neurons % rows == 0:
            return rows, neurons // rows
    rows = int(np.ceil(np.sqrt(neurons)))
    return rows, int(np.ceil(neurons / rows))


def to_grid(values: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Reshape to the neuron grid, zero-padding any surplus cells."""

    flat = values.reshape(-1)
    if flat.size < grid[0] * grid[1]:
        flat = np.concatenate([flat, np.zeros(grid[0] * grid[1] - flat.size, dtype=flat.dtype)])
    return flat.reshape(grid)


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=-1, keepdims=True)


@torch.no_grad()
def run_condition(
    model: torch.nn.Module,
    recorders: list[tuple[str, torch.nn.Module]],
    x: torch.Tensor,
    device: torch.device,
    spec: TemporalPerturbation | None,
    seed: int,
) -> dict[str, Any]:
    """One recorded forward pass; identical seeding to the analysis script."""

    set_seed(seed)
    model.eval()
    model.set_perturbation(spec)
    for _, module in recorders:
        module.record_voltage = True
        module.input_trace = None
        module.voltage_trace = None
        module.spike_trace = None
    logits_seq, stats = model(x.to(device), return_stats=True, capture_example=True, return_sequence=True)
    # Conv models record [T, B, C, H, W]; flatten to [T, B, N] so sample
    # selection, grids, and heatmaps treat every layer uniformly.
    def to_neurons(tensor: torch.Tensor) -> np.ndarray:
        flat = tensor.reshape(tensor.shape[0], tensor.shape[1], -1)
        return flat.numpy().astype(np.float32)

    layers: dict[str, dict[str, np.ndarray | None]] = {}
    for name, module in recorders:
        voltage = getattr(module, "voltage_trace", None)
        layers[name] = {"voltage": None if voltage is None else to_neurons(voltage)}
    for name, (raw, edited) in (stats.layer_examples or {}).items():
        entry = layers.setdefault(name, {})
        entry["raw"] = to_neurons(raw)
        entry["edited"] = to_neurons(edited)
    for _, module in recorders:
        module.record_voltage = False
        module.input_trace = None
        module.voltage_trace = None
        module.spike_trace = None
    model.set_perturbation(None)
    return {
        "logits": logits_seq.cpu().numpy().astype(np.float32),
        "layers": layers,
    }


def auto_sample_index(runs: dict[str, dict[str, Any]], response_layer: str) -> int:
    """Most informative sample: largest voltage deviation plus spike mismatch."""

    clean_v = runs["clean"]["layers"][response_layer]["voltage"]
    deviation = sum(
        np.abs(runs[condition]["layers"][response_layer]["voltage"] - clean_v).mean(axis=(0, 2))
        for condition in ("deletion", "insertion")
    )
    clean_s = runs["clean"]["layers"][response_layer]["edited"] != 0
    mismatch = sum(
        np.not_equal(runs[condition]["layers"][response_layer]["edited"] != 0, clean_s).sum(axis=(0, 2))
        for condition in ("deletion", "insertion")
    ).astype(np.float64)
    score = deviation / max(deviation.max(), 1e-12) + mismatch / max(mismatch.max(), 1)
    return int(np.argmax(score))


def resolve_samples(spec: str, runs: dict[str, dict[str, Any]], response_layer: str, batch_size: int) -> list[int]:
    text = spec.strip().lower()
    if text == "auto":
        return [auto_sample_index(runs, response_layer)]
    indices = [int(item) for item in spec.split(",") if item.strip()]
    if not indices or any(not 0 <= index < batch_size for index in indices):
        raise ValueError(f"--sample indices must be in [0, {batch_size - 1}] or 'auto'")
    return indices


def condition_series(run: dict[str, Any], sample: int, t_steps: int) -> dict[str, np.ndarray]:
    """Per-timestep arrays for one condition and one sample."""

    edit = run["layers"]["__edit_layer__"]
    response = run["layers"]["__response_layer__"]
    logits = run["logits"][:, sample]
    running = np.cumsum(logits, axis=0) / np.arange(1, t_steps + 1)[:, None]
    return {
        "e_raw": edit["raw"][:, sample],
        "e_edited": edit["edited"][:, sample],
        "r_voltage": response["voltage"][:, sample],
        "r_raw": response["raw"][:, sample],
        "r_edited": response["edited"][:, sample],
        "probs": softmax(running),
        "preds": running.argmax(axis=1),
    }


def spike_map(values: np.ndarray, grid: tuple[int, int], deleted=None, inserted=None) -> np.ndarray:
    padded = to_grid(values, grid) != 0
    rgb = np.tile(COLOR_BACKGROUND, (padded.size, 1))
    rgb[padded.reshape(-1)] = COLOR_SPIKE
    if deleted is not None:
        rgb[to_grid(deleted.astype(np.float32), grid).reshape(-1) != 0] = COLOR_DELETED
    if inserted is not None:
        rgb[to_grid(inserted.astype(np.float32), grid).reshape(-1) != 0] = COLOR_INSERTED
    return rgb.reshape(grid[0], grid[1], 3)


def draw_spike_rings(ax, mask: np.ndarray, grid: tuple[int, int], color: str, size: float, width: float) -> None:
    positions = np.argwhere(to_grid(mask.astype(np.float32), grid) != 0)
    if positions.size:
        ax.scatter(
            positions[:, 1],
            positions[:, 0],
            s=size,
            facecolors="none",
            edgecolors=color,
            linewidths=width,
        )


def render_sample_animation(
    out_gif: Path,
    out_preview: Path,
    *,
    level: float,
    edit_scope: str,
    sample: int,
    label: int,
    num_classes: int,
    x_in: np.ndarray,
    edit_layer: str,
    response_layer: str,
    series: dict[str, dict[str, np.ndarray]],
    duration_ms: int,
    dpi: int,
    max_frames: int,
    write_gif: bool = True,
) -> int:
    """Draw one frame per timestep and assemble the GIF; returns the preview timestep."""

    t_steps, input_features = x_in.shape
    frames_to_draw = min(t_steps, max_frames) if max_frames > 0 else t_steps

    clean = series["clean"]
    edit_grid = grid_shape(clean["e_raw"].shape[1])
    response_grid = grid_shape(clean["r_raw"].shape[1])

    dv = {
        condition: series[condition]["r_voltage"] - clean["r_voltage"]
        for condition in ("deletion", "insertion")
    }
    response_mag = np.concatenate(
        [series[condition]["r_voltage"].ravel() for condition in CONDITIONS]
    )
    voltage_hi = float(np.quantile(response_mag, 0.9995))
    voltage_hi = max(voltage_hi, 1e-4)
    dv_magnitude = np.concatenate([np.abs(dv[condition]).ravel() for condition in ("deletion", "insertion")])
    dv_lim = float(np.quantile(dv_magnitude, 0.9995))
    dv_lim = max(dv_lim, 1e-6)

    # Preview frame: where the perturbed hidden layers diverge most from clean,
    # combining voltage deviation with extra/missing downstream spikes so the
    # chosen timestep shows active divergence rather than a silent gap.
    clean_spikes_all = clean["r_edited"] != 0
    voltage_div = np.abs(dv["deletion"]).mean(axis=1) + np.abs(dv["insertion"]).mean(axis=1)
    spike_div = np.zeros(t_steps, dtype=np.float64)
    for condition in ("deletion", "insertion"):
        cond_spikes_all = series[condition]["r_edited"] != 0
        spike_div += np.count_nonzero(cond_spikes_all & ~clean_spikes_all, axis=1)
        spike_div += np.count_nonzero(clean_spikes_all & ~cond_spikes_all, axis=1)
    divergence = voltage_div / max(voltage_div.max(), 1e-12) + spike_div / max(spike_div.max(), 1)
    preview_t = int(np.argmax(divergence[:frames_to_draw]))

    plt.rcParams.update({"font.size": 8})
    fig = plt.figure(figsize=(15.5, 10.5), dpi=dpi)
    gs = fig.add_gridspec(
        5,
        3,
        height_ratios=[0.42, 1.15, 1.15, 1.5, 0.55],
        hspace=0.68,
        wspace=0.16,
        left=0.055,
        right=0.99,
        top=0.93,
        bottom=0.05,
    )
    ax_input = fig.add_subplot(gs[0, :])
    ax_edit = [fig.add_subplot(gs[1, col]) for col in range(3)]
    ax_resp = [fig.add_subplot(gs[2, col]) for col in range(3)]
    ax_read = [fig.add_subplot(gs[3, col]) for col in range(3)]
    ax_time = fig.add_subplot(gs[4, :])

    class_colors = plt.get_cmap("tab20")
    timeline = np.zeros((3, t_steps, 3))
    for row, condition in enumerate(CONDITIONS):
        colors = class_colors((series[condition]["preds"] + 0.5) / num_classes)[:, :3]
        timeline[row] = colors

    edit_legend = [
        Patch(facecolor=COLOR_SPIKE, label="spike"),
        Patch(facecolor=COLOR_DELETED, label="deleted"),
        Patch(facecolor=COLOR_INSERTED, label="inserted"),
    ]
    response_legend = [
        Line2D([], [], marker="o", markeredgecolor="white", markerfacecolor="none", ls="", label="spike"),
        Line2D([], [], marker="o", markeredgecolor="tab:red", markerfacecolor="none", ls="", label="extra vs clean"),
        Line2D([], [], marker="o", markeredgecolor="tab:blue", markerfacecolor="none", ls="", label="missing vs clean"),
    ]

    def draw_frame(t: int) -> None:
        fig.suptitle(
            f"t = {t + 1}/{t_steps}   |   p = {level:g} ({edit_scope}-matched edits)   |   "
            f"sample {sample}, label {label}",
            fontsize=11,
            y=0.985,
        )

        ax_input.clear()
        ax_input.imshow(x_in[t][None, :], aspect="auto", cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax_input.set_xticks([])
        ax_input.set_yticks([])
        ax_input.set_ylabel("input", fontsize=8)

        raw_t = clean["e_raw"][t]
        counts = {}
        for condition in ("deletion", "insertion"):
            edited_t = series[condition]["e_edited"][t]
            counts[condition] = int(np.count_nonzero((raw_t != 0) != (edited_t != 0)))
        edit_titles = {
            "clean": f"{edit_layer} raw spikes ({int(np.count_nonzero(raw_t))} at t)",
            "deletion": f"{edit_layer} deletion — {counts['deletion']} deleted at t (blue)",
            "insertion": f"{edit_layer} insertion — {counts['insertion']} inserted at t (red)",
        }
        for col, condition in enumerate(CONDITIONS):
            ax = ax_edit[col]
            ax.clear()
            if condition == "clean":
                image = spike_map(raw_t, edit_grid)
            elif condition == "deletion":
                deleted_t = (raw_t != 0) & (series[condition]["e_edited"][t] == 0)
                image = spike_map(raw_t, edit_grid, deleted=deleted_t)
            else:
                inserted_t = (raw_t == 0) & (series[condition]["e_edited"][t] != 0)
                image = spike_map(raw_t, edit_grid, inserted=inserted_t)
            ax.imshow(image, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(edit_titles[condition], fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{edit_layer}\nspikes", fontsize=8)
                ax.legend(handles=edit_legend, fontsize=6, loc="upper right", framealpha=0.75)

        clean_spikes_t = clean["r_edited"][t] != 0
        resp_titles = {}
        for condition in ("deletion", "insertion"):
            cond_spikes_t = series[condition]["r_edited"][t] != 0
            extra = int(np.count_nonzero(cond_spikes_t & ~clean_spikes_t))
            missing = int(np.count_nonzero(clean_spikes_t & ~cond_spikes_t))
            resp_titles[condition] = (
                f"{response_layer} ΔV vs clean — extra {extra} / missing {missing}"
            )
        for col, condition in enumerate(CONDITIONS):
            ax = ax_resp[col]
            ax.clear()
            if condition == "clean":
                ax.imshow(to_grid(clean["r_voltage"][t], response_grid), cmap="magma", vmin=0.0, vmax=voltage_hi)
                ax.set_title(
                    f"{response_layer} voltage ({int(np.count_nonzero(clean_spikes_t))} spikes at t)",
                    fontsize=9,
                )
                draw_spike_rings(ax, clean_spikes_t, response_grid, "white", 30, 0.8)
                ax.legend(handles=response_legend, fontsize=6, loc="upper right", framealpha=0.75)
            else:
                ax.imshow(to_grid(dv[condition][t], response_grid), cmap="RdBu_r", vmin=-dv_lim, vmax=dv_lim)
                ax.set_title(resp_titles[condition], fontsize=9)
                cond_spikes_t = series[condition]["r_edited"][t] != 0
                draw_spike_rings(ax, clean_spikes_t & cond_spikes_t, response_grid, "white", 22, 0.5)
                draw_spike_rings(ax, clean_spikes_t & ~cond_spikes_t, response_grid, "tab:blue", 34, 0.9)
                draw_spike_rings(ax, ~clean_spikes_t & cond_spikes_t, response_grid, "tab:red", 34, 0.9)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"{response_layer}\nΔV / V", fontsize=8)

        true_label = label
        for col, condition in enumerate(CONDITIONS):
            ax = ax_read[col]
            ax.clear()
            probs = series[condition]["probs"][t]
            prediction = int(series[condition]["preds"][t])
            ax.bar(np.arange(num_classes), probs, color=CONDITION_TEXT_COLORS[condition], width=0.8)
            ax.plot(true_label, READOUT_MARKER_EDGE, marker="v", color="black", clip_on=False, ms=5)
            ax.set_ylim(0.0, 1.12)
            ax.set_xlim(-0.8, num_classes - 0.2)
            ax.set_xticks([0, 5, 10, 15])
            ax.grid(axis="y", alpha=0.2)
            ax.set_title(
                f"{condition}: pred {prediction} (p={probs[prediction]:.2f})",
                fontsize=9,
                color=CONDITION_TEXT_COLORS[condition],
            )
            if col == 0:
                ax.set_ylabel("readout\nP(class)", fontsize=8)
            if col == 1:
                ax.set_xlabel("class", fontsize=8)

        ax_time.clear()
        shown = timeline.copy()
        shown[:, t + 1 :] *= 0.3
        ax_time.imshow(shown, aspect="auto", interpolation="nearest")
        ax_time.axvline(t, color="white", lw=1.1)
        ax_time.axvline(t, color="black", lw=0.4)
        ax_time.set_yticks(range(3), CONDITIONS)
        ax_time.set_xticks(range(0, t_steps, 20))
        ax_time.set_xlabel("timestep")
        ax_time.set_title("running prediction (dimmed = future)", fontsize=9)

    if write_gif:
        frames: list[Image.Image] = []
        for t in range(frames_to_draw):
            draw_frame(t)
            fig.canvas.draw()
            buffer = np.asarray(fig.canvas.buffer_rgba())
            frame = Image.fromarray(buffer[:, :, :3]).convert(
                "P", palette=Image.ADAPTIVE, colors=256
            )
            frames.append(frame)

        frames[0].save(
            out_gif,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
        )

    # Static preview at the most divergent timestep.
    draw_frame(preview_t)
    fig.canvas.draw()
    buffer = np.asarray(fig.canvas.buffer_rgba())
    Image.fromarray(buffer[:, :, :3]).save(out_preview)
    plt.close(fig)
    return preview_t


def update_analysis_readme(analysis_dir: Path, entries: list[dict[str, Any]]) -> None:
    readme = analysis_dir / "README.md"
    if not readme.exists() or not entries:
        return
    start = "<!-- timestep-animation:start -->"
    end = "<!-- timestep-animation:end -->"

    def entry_line(entry: dict[str, Any]) -> str:
        return (
            f"- p=`{entry['level']:g}`, sample {entry['sample']} "
            f"(label {entry['label']}): "
            f"![animation]({entry['gif'].relative_to(analysis_dir)})"
        )

    # Merge with any existing animation list so GIFs from earlier runs at
    # other levels are kept; entries from the current run take precedence.
    existing: dict[tuple[float, int], str] = {}
    text = readme.read_text()
    if start in text and end in text:
        for line in text[text.index(start) : text.index(end)].splitlines():
            match = re.match(r"- p=`([0-9.]+)`, sample (\d+)", line)
            if match:
                existing[(round(float(match.group(1)), 6), int(match.group(2)))] = line
    merged = {**existing, **{(round(entry["level"], 6), entry["sample"]): entry_line(entry) for entry in entries}}
    lines = [
        start,
        "## Per-timestep animations",
        "",
        "One GIF per edit level (one frame per timestep, clean/deletion/insertion side by side):",
        "",
        *[merged[key] for key in sorted(merged)],
        "",
        end,
    ]
    block = "\n".join(lines)
    if start in text and end in text:
        head = text[: text.index(start)]
        tail = text[text.index(end) + len(end) :]
        text = head + block + tail
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    readme.write_text(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render per-timestep GIF animations of matched spike insertion/deletion "
            "for an existing spike-edit analysis directory."
        )
    )
    parser.add_argument("--analysis-dir", required=True, help="Directory containing spike_edit_analysis.json")
    parser.add_argument("--config", default=None, help="Override the config path from the analysis metadata")
    parser.add_argument("--checkpoint", default=None, help="Override the checkpoint path from the analysis metadata")
    parser.add_argument("--levels", default=None, help="Comma-separated edit probabilities; default: metadata levels")
    parser.add_argument("--edit-scope", choices=("sequence", "timestep"), default=None, help="Override metadata edit scope")
    parser.add_argument("--samples", type=int, default=None, help="Number of test samples to load (default: metadata)")
    parser.add_argument(
        "--sample",
        default="auto",
        help="'auto' picks the most affected sample; or comma-separated diagnostic-sample indices",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--duration-ms", type=int, default=100, help="Display time per frame in the GIF")
    parser.add_argument("--dpi", type=int, default=100, help="Frame resolution")
    parser.add_argument("--max-frames", type=int, default=0, help="Render only the first N timesteps (0 = all)")
    parser.add_argument("--restart", action="store_true", help="Re-render GIFs that already exist")
    parser.add_argument(
        "--no-readme",
        action="store_true",
        help="Skip updating the analysis README.md (useful when rendering levels in parallel)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analysis_dir = Path(args.analysis_dir)
    metadata_path = analysis_dir / "spike_edit_analysis.json"
    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text()).get("metadata", {})
    if args.config is None and not metadata.get("config"):
        raise SystemExit("No --config given and the analysis metadata has no config path")
    if args.checkpoint is None and not metadata.get("checkpoint"):
        raise SystemExit("No --checkpoint given and the analysis metadata has no checkpoint path")

    config_path = Path(args.config or metadata["config"])
    checkpoint_path = Path(args.checkpoint or metadata["checkpoint"])
    edit_scope = args.edit_scope or str(metadata.get("edit_scope", "sequence"))
    if args.levels is not None:
        levels = parse_levels(args.levels)
    else:
        levels = [float(value) for value in metadata.get("diagnostic_levels") or [0.2]]
    diagnostic_samples = args.samples or int(metadata.get("diagnostic_samples", 16))

    cfg = load_config(config_path)
    device = device_from_config(cfg, args.device)
    loader_cfg = cfg.setdefault("dataset", {}).setdefault("loader", {})
    if args.num_workers is not None:
        loader_cfg["num_workers"] = args.num_workers
    if args.eval_batch_size is not None:
        loader_cfg["eval_batch_size"] = args.eval_batch_size
    loader_cfg["pin_memory"] = device.type == "cuda"
    loaders = make_loaders(cfg)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_cfg = state.get("config", {}) if isinstance(state, dict) else {}
    if not isinstance(checkpoint_cfg, dict):
        checkpoint_cfg = {}
    # Width/depth sweep checkpoints store the trained architecture; the base
    # config file only carries the default hidden layer sizes.
    checkpoint_hidden = checkpoint_cfg.get("model", {}).get("hidden_layers")
    if checkpoint_hidden:
        cfg.setdefault("model", {})["hidden_layers"] = [int(v) for v in checkpoint_hidden]
    model = build_model(cfg.get("model", {}), loaders.input_channels, loaders.num_classes).to(device)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    model.eval()

    # Same seeding scheme as run_spike_edit_analysis.py, so the edits shown in
    # the animation are statistically identical to the saved diagnostics.
    seed = int(checkpoint_cfg.get("seed", cfg.get("seed", 0))) + 50_000
    diagnostic_seed = seed + 9_000_000

    x, labels = collect_examples(loaders.test, diagnostic_samples)
    recorders = voltage_recorders(model)
    layer_names = [name for name, _ in recorders]
    if len(layer_names) < 2:
        raise SystemExit("The animation needs at least two spiking layers (edit layer + response layer)")
    edit_layer, response_layer = layer_names[0], layer_names[1]

    print(f"Running clean forward on {x.shape[0]} samples ({device})...", flush=True)
    runs = {"clean": run_condition(model, recorders, x, device, None, diagnostic_seed)}

    entries: list[dict[str, Any]] = []
    for level in levels:
        level_dir = analysis_dir / "diagnostics" / level_key(level)
        level_dir.mkdir(parents=True, exist_ok=True)
        for condition in ("deletion", "insertion"):
            operation = scoped_operation(OPERATIONS[condition], edit_scope)
            print(f"[{level_key(level)}] running {condition} forward ({operation})...", flush=True)
            runs[condition] = run_condition(
                model,
                recorders,
                x,
                device,
                TemporalPerturbation(
                    operation,
                    level,
                    layer=metadata.get("perturb_layer") if metadata.get("perturb_layer") not in (None, "all") else None,
                    exclude_layer=metadata.get("excluded_perturb_layer"),
                ),
                diagnostic_seed,
            )
        # Map the generic edit/response layer roles onto the recorded layers.
        for run in runs.values():
            run["layers"]["__edit_layer__"] = run["layers"][edit_layer]
            run["layers"]["__response_layer__"] = run["layers"][response_layer]

        for sample in resolve_samples(args.sample, runs, response_layer, x.shape[0]):
            gif_path = level_dir / f"spike_edit_animation_sample{sample}.gif"
            preview_path = level_dir / f"spike_edit_animation_sample{sample}_preview.png"
            write_gif = args.restart or not gif_path.exists()
            if not write_gif and preview_path.exists():
                print(f"[resume] {gif_path}", flush=True)
                entries.append(
                    {"level": level, "sample": sample, "label": int(labels[sample]), "gif": gif_path}
                )
                continue
            series = {
                condition: condition_series(runs[condition], sample, x.shape[1]) for condition in CONDITIONS
            }
            action = "rendering" if write_gif else "previewing"
            print(f"[{level_key(level)}] {action} sample {sample}...", flush=True)
            preview_t = render_sample_animation(
                gif_path,
                preview_path,
                level=level,
                edit_scope=edit_scope,
                sample=sample,
                label=int(labels[sample]),
                num_classes=loaders.num_classes,
                x_in=x[sample].reshape(x.shape[1], -1).numpy().astype(np.float32),
                edit_layer=edit_layer,
                response_layer=response_layer,
                series=series,
                duration_ms=args.duration_ms,
                dpi=args.dpi,
                max_frames=args.max_frames,
                write_gif=write_gif,
            )
            entries.append({"level": level, "sample": sample, "label": int(labels[sample]), "gif": gif_path})
            print(
                f"[{level_key(level)}] wrote {gif_path} "
                f"(preview timestep t={preview_t} -> {preview_path.name})",
                flush=True,
            )
        for name, run in runs.items():
            run["layers"].pop("__edit_layer__", None)
            run["layers"].pop("__response_layer__", None)

    if not args.no_readme:
        update_analysis_readme(analysis_dir, entries)
    print(f"Done. {len(entries)} animation(s) under {analysis_dir / 'diagnostics'}", flush=True)


if __name__ == "__main__":
    main()
