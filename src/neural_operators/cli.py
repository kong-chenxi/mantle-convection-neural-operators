# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: command-dependent.
# Neural-operator commands use docs/neural_operator.yml; Underworld and h5-conversion commands use docs/numerical.yml.

import json
import os
import sys


def _read_json(config_file):
    with open(config_file, "r") as f:
        return json.load(f)


def _config_arg():
    if len(sys.argv) < 2:
        raise SystemExit("Please provide a JSON config file.")
    return sys.argv[1]


def create_random_temperature_fields_cli():
    from neural_operators.data.random_fields import create_random_temperature_fields

    config = _read_json(_config_arg())
    create_random_temperature_fields(config)


def data_driven_training_cli():
    from neural_operators.training.train_data_driven import train_data_driven

    config = _read_json(_config_arg())
    train_data_driven(config)


def stokes_pino_training_cli():
    from neural_operators.training.train_stokes_pino import train_stokes_pino

    config = _read_json(_config_arg())
    train_stokes_pino(config)


def npy2h5_cli():
    from tools.transfer_npy_to_h5 import transfer_npy_to_h5

    config = _read_json(_config_arg())
    transfer_npy_to_h5(config)


def h52train_cli():
    from tools.transfer_h5_to_train import transfer_h5_to_train

    config = _read_json(_config_arg())
    transfer_h5_to_train(config)


def numerical_convection_cli():
    from numerical.uw_integrator import run_underworld_convection

    config = _read_json(_config_arg())

    if len(sys.argv) > 2:
        config.setdefault("run", {})["run_note"] = sys.argv[2]
    if len(sys.argv) > 3:
        config.setdefault("run", {})["data_vol"] = int(sys.argv[3])
    if len(sys.argv) > 4:
        config.setdefault("run", {})["no_begin"] = int(sys.argv[4])

    config["_repo_root"] = os.getcwd()
    run_underworld_convection(config)


def list_model_registry_cli():
    from neural_operators.models.registry import list_model_names, load_model_registry

    registry_file = sys.argv[1] if len(sys.argv) > 1 else None
    registry = load_model_registry(registry_file, base_dir=os.getcwd())
    for name in list_model_names(registry):
        entry = registry["models"][name]
        print(name + "\t" + entry.get("operator_type", ""))


def _resolve_path(path, base_dir):
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir, path)


def _load_temperature(input_cfg, base_dir):
    import numpy as np

    temperature_file = _resolve_path(input_cfg["temperature_file"], base_dir)
    temp = np.load(temperature_file)
    if temp.ndim == 3:
        sample_index = input_cfg.get("sample_index", 0)
        temp = temp[sample_index]
    if temp.ndim != 2:
        raise ValueError(f"Expected 2D or 3D temperature array, got shape {temp.shape}")
    return temp


def run_forward_integration_cli():
    import numpy as np
    import torch

    from neural_operators.applications.forward_integration import integrate_forward_operator
    from neural_operators.models.loaders import model

    config = _read_json(_config_arg())
    base_dir = os.getcwd()

    device = config.get("device", "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    operator = model(
        type=config["type"],
        registry_file=config.get("model_registry", None),
        device=device,
        base_dir=base_dir,
        require_checkpoint=config.get("require_checkpoint", True),
    )

    temp = _load_temperature(config["input"], base_dir)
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

    output_file = _resolve_path(config["output"]["file"], base_dir)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    np_result = {key: value.detach().cpu().numpy() for key, value in result.items()}
    np.savez(output_file, **np_result)
    print("Saved " + output_file)
