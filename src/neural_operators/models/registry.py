# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import copy
import json
import os


_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
_DEFAULT_REGISTRY_FILE = os.path.join(_CONFIG_DIR, "model_registry.json")
_USER_REGISTRY_FILE = os.path.join(_CONFIG_DIR, "model_registry.user.json")
_CURRENT_REGISTRY_FILE = _DEFAULT_REGISTRY_FILE


def _resolve_path(path, base_dir=None):
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return path
    if base_dir is not None:
        return os.path.abspath(os.path.join(base_dir, path))
    return os.path.abspath(path)


def _write_model_registry(registry, registry_file):
    os.makedirs(os.path.dirname(registry_file), exist_ok=True)
    with open(registry_file, "w") as f:
        json.dump(registry, f, indent=2)
        f.write("\n")


def _update_entry(entry, updates):
    for key, value in updates.items():
        if key in ("model", "physics", "normalization") and isinstance(value, dict):
            entry.setdefault(key, {})
            entry[key].update(value)
        else:
            entry[key] = value
    return entry


def load_model_registry(registry_file=None, base_dir=None):
    global _CURRENT_REGISTRY_FILE

    if registry_file is None:
        registry_file = _CURRENT_REGISTRY_FILE
    else:
        registry_file = _resolve_path(registry_file, base_dir)
        _CURRENT_REGISTRY_FILE = registry_file

    with open(registry_file, "r") as f:
        registry = json.load(f)
    return registry


def update_model_registry(type, registry_file=None, base_dir=None, **updates):
    global _CURRENT_REGISTRY_FILE

    if registry_file is None:
        source_file = _CURRENT_REGISTRY_FILE
    else:
        source_file = _resolve_path(registry_file, base_dir)

    if os.path.abspath(source_file) == os.path.abspath(_DEFAULT_REGISTRY_FILE) and os.path.exists(_USER_REGISTRY_FILE):
        with open(_USER_REGISTRY_FILE, "r") as f:
            registry = json.load(f)
    else:
        registry = load_model_registry(source_file)
    models = registry.get("models", {})
    if type not in models:
        available = ", ".join(sorted(models.keys()))
        raise KeyError(f"Unknown model type '{type}'. Available types: {available}")

    registry["models"][type] = _update_entry(models[type], updates)

    if os.path.abspath(source_file) == os.path.abspath(_DEFAULT_REGISTRY_FILE):
        target_file = _USER_REGISTRY_FILE
    else:
        target_file = source_file

    _write_model_registry(registry, target_file)
    _CURRENT_REGISTRY_FILE = target_file
    return copy.deepcopy(registry["models"][type])


def list_model_names(registry):
    return sorted(registry.get("models", {}).keys())
