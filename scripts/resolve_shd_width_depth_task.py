from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

import yaml


def load_sweep(path: Path) -> tuple[list[tuple[str, Path, int, int, str]], dict[str, Any]]:
    payload: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    base_configs = payload["base_configs"]
    widths = [int(value) for value in payload["hidden_widths"]]
    depths = [int(value) for value in payload["hidden_depths"]]
    prefix = str(payload.get("experiment", {}).get("name_prefix", "shd_matched"))
    tasks = []
    for depth, width, (neuron, config) in itertools.product(
        depths, widths, base_configs.items()
    ):
        run_name = f"{prefix}_{neuron}_mlp_w{width}_d{depth}"
        tasks.append((str(neuron), Path(config), width, depth, run_name))
    return tasks, dict(payload["analysis"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve one SHD width/depth sweep array task.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--task-id", required=True, type=int)
    args = parser.parse_args()
    tasks, analysis = load_sweep(args.config)
    if not 0 <= args.task_id < len(tasks):
        parser.error(f"task ID must be in 0..{len(tasks) - 1}")
    neuron, config, width, depth, run_name = tasks[args.task_id]
    # One value per line is intentionally easy and safe for Bash mapfile.
    print(neuron)
    print(config)
    print(width)
    print(depth)
    print(run_name)
    print(",".join(str(value) for value in analysis["levels"]))
    print(int(analysis["repeats"]))
    print(",".join(str(value) for value in analysis["diagnostic_levels"]))
    print(int(analysis["diagnostic_samples"]))
    print(int(analysis["voltage_neurons"]))


if __name__ == "__main__":
    main()
