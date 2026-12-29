from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import make_loaders
from src.models import build_model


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


def _class_names(dataset_name: str, num_classes: int) -> list[str]:
    if dataset_name in {"cifar10", "cifar10dvs", "cifar10-dvs"}:
        return CIFAR10_CLASSES
    return [f"class {idx}" for idx in range(num_classes)]


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _pick_different_predicted_classes(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    selected_x = []
    selected_y = []
    selected_pred = []
    seen = set()
    model.eval()
    model.set_shuffle(False)
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device, non_blocking=True))
            pred = logits.argmax(dim=1).cpu()
            for i, cls in enumerate(pred.tolist()):
                if cls in seen:
                    continue
                seen.add(cls)
                selected_x.append(x[i].cpu())
                selected_y.append(y[i].cpu())
                selected_pred.append(pred[i].cpu())
                if len(selected_x) >= count:
                    return torch.stack(selected_x), torch.stack(selected_y), torch.stack(selected_pred)
    if not selected_x:
        raise RuntimeError("Could not find any samples to plot")
    return torch.stack(selected_x), torch.stack(selected_y), torch.stack(selected_pred)


def _active_neurons(spikes: torch.Tensor, max_neurons: int) -> np.ndarray:
    flat = spikes.reshape(spikes.shape[0], -1).numpy()
    counts = flat.sum(axis=0)
    active = np.argsort(-counts)
    active = active[counts[active] > 0][:max_neurons]
    if active.size == 0:
        active = np.arange(min(max_neurons, flat.shape[1]))
    return active


def plot_samples(
    layer_spikes: torch.Tensor,
    labels: torch.Tensor,
    preds: torch.Tensor,
    output_path: Path,
    layer: str,
    max_neurons: int,
    class_names: list[str],
) -> None:
    n = layer_spikes.shape[1]
    fig, axes = plt.subplots(n, 1, figsize=(11, max(2.2, 1.9 * n)), sharex=True)
    if n == 1:
        axes = [axes]
    for sample_idx, ax in enumerate(axes):
        sample = layer_spikes[:, sample_idx].reshape(layer_spikes.shape[0], -1)
        active = _active_neurons(sample, max_neurons=max_neurons)
        arr = sample[:, active].numpy()
        tt, nn = np.where(arr > 0)
        ax.scatter(tt, nn, s=4, color="#1f2933")
        true_id = int(labels[sample_idx])
        pred_id = int(preds[sample_idx])
        true_name = class_names[true_id] if true_id < len(class_names) else f"class {true_id}"
        pred_name = class_names[pred_id] if pred_id < len(class_names) else f"class {pred_id}"
        ax.set_ylabel(f"sample {sample_idx}")
        ax.set_title(f"true: {true_name} ({true_id})  pred: {pred_name} ({pred_id})", loc="left", fontsize=9)
        ax.grid(True, axis="x", alpha=0.2)
    axes[-1].set_xlabel("timestep")
    fig.suptitle(f"Clean spike rasters from {layer}: different predicted classes", y=0.995)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=170)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot clean spikes for samples classified into different classes.")
    parser.add_argument("--config", default="config/cifar10_rf.yaml")
    parser.add_argument("--checkpoint", default="results/cifar10_rf/checkpoint_best.pt")
    parser.add_argument("--output", default="results/cifar10_rf/different_class_spike_examples.png")
    parser.add_argument("--layer", default="classifier", help="Layer name: conv0, conv1, conv2, conv3, classifier.")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-neurons", type=int, default=160)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["dataset"]["loader"]["num_workers"] = args.num_workers
    device = _device(args.device)
    loaders = make_loaders(cfg)
    model = build_model(cfg["model"], loaders.input_channels, loaders.num_classes).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])

    x, y, pred = _pick_different_predicted_classes(model, loaders.test, device, args.samples)
    with torch.no_grad():
        model.set_shuffle(False)
        _, stats = model(x.to(device), return_stats=True, capture_example=True)
    if stats.layer_examples is None or args.layer not in stats.layer_examples:
        available = sorted(stats.layer_examples or {})
        raise RuntimeError(f"Layer {args.layer!r} not captured. Available layers: {available}")
    clean_spikes, _ = stats.layer_examples[args.layer]
    output = Path(args.output)
    class_names = _class_names(str(cfg["dataset"]["name"]).lower(), loaders.num_classes)
    plot_samples(clean_spikes, y, pred, output, args.layer, args.max_neurons, class_names)
    print(f"wrote {output}")
    for idx, (true_id, pred_id) in enumerate(zip(y.tolist(), pred.tolist())):
        print(f"sample {idx}: true={true_id} pred={pred_id}")


if __name__ == "__main__":
    main()
