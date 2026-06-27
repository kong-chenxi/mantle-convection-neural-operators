# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neural_operators.applications.forward_integration import integrate_forward_operator
from neural_operators.models.loaders import model


def _resolve_path(path, base_dir):
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir, path)


def _load_temperature(input_cfg, base_dir):
    temperature_file = _resolve_path(input_cfg["temperature_file"], base_dir)
    temp = np.load(temperature_file)
    if temp.ndim == 3:
        sample_index = input_cfg.get("sample_index", 0)
        temp = temp[sample_index]
    if temp.ndim != 2:
        raise ValueError(f"Expected 2D or 3D temperature array, got shape {temp.shape}")
    return temp


def main(config_file):
    repo_root = Path(__file__).resolve().parents[1]
    with open(config_file, "r") as f:
        config = json.load(f)

    device = config.get("device", "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    operator = model(
        type=config["type"],
        registry_file=config.get("model_registry", None),
        device=device,
        base_dir=str(repo_root),
        require_checkpoint=config.get("require_checkpoint", True),
    )

    temp = _load_temperature(config["input"], str(repo_root))
    result = integrate_forward_operator(
        operator.torch_model,
        temp,
        operator.entry,
        n_steps=config["integration"]["n_steps"],
        rayleigh_number=config["input"].get("rayleigh_number", operator.entry.get("physics", {}).get("Ra", None)),
        enforce_bc=config["integration"].get("enforce_boundary_conditions", True),
        save_velocity=config["integration"].get("save_velocity", True),
    )
    operator.delete()

    output_file = _resolve_path(config["output"]["file"], str(repo_root))
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    np_result = {key: value.detach().cpu().numpy() for key, value in result.items()}
    np.savez(output_file, **np_result)
    print("Saved " + output_file)


if __name__ == "__main__":
    main(sys.argv[1])
