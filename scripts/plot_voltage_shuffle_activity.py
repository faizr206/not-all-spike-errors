from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import make_loaders
from src.models import build_model
from src.report import append_voltage_activity_list
from src.voltage_activity import generate_voltage_shuffle_activity_plots


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot membrane voltage traces from clean and spike-shuffled forward passes.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--layers", default=None, help="Comma-separated layer names or 'all'.")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--neurons", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["dataset"]["loader"]["num_workers"] = args.num_workers
    voltage_cfg = dict(cfg.get("eval", {}).get("voltage_activity", {}))
    if args.layers is not None:
        voltage_cfg["layers"] = args.layers
    if args.samples is not None:
        voltage_cfg["samples"] = args.samples
    if args.neurons is not None:
        voltage_cfg["neurons"] = args.neurons
    cfg.setdefault("eval", {})["voltage_activity"] = voltage_cfg

    device = _device(args.device)
    loaders = make_loaders(cfg)
    model = build_model(cfg["model"], loaders.input_channels, loaders.num_classes).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state.get("model_state_dict")))
    written = generate_voltage_shuffle_activity_plots(
        Path(args.output_dir),
        cfg,
        model,
        loaders.test,
        device,
        loaders.num_classes,
    )
    for filename in written:
        print(f"wrote {Path(args.output_dir) / filename}")
    append_voltage_activity_list(Path(args.output_dir) / "report.md", written)


if __name__ == "__main__":
    main()
