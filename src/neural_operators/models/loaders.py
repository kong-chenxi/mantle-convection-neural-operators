# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import os
import copy
import urllib.request

import torch
from neuralop.models import TFNO
from neuralop.layers.embeddings import GridEmbedding2D

from neural_operators.models.registry import load_model_registry


def _resolve_path(path, base_dir=None):
    path = os.path.expanduser(str(path))
    if os.path.isabs(path):
        return path
    if base_dir is not None:
        return os.path.abspath(os.path.join(base_dir, path))
    return os.path.abspath(path)


def _get_model_entry(registry, type):
    models = registry.get("models", {})
    if type not in models:
        available = ", ".join(sorted(models.keys()))
        raise KeyError(f"Unknown model type '{type}'. Available types: {available}")
    entry = copy.deepcopy(models[type])
    entry["type"] = type
    return entry


def _resolve_checkpoint(entry, base_dir=None):
    checkpoint = entry.get("checkpoint", "")
    if checkpoint == "":
        return ""
    return _resolve_path(checkpoint, base_dir)


def _build_tfno_from_entry(entry, device="cpu"):
    model_cfg = entry["model"]
    if model_cfg["architecture"] != "TFNO":
        raise ValueError(f"Unsupported architecture: {model_cfg['architecture']}")

    in_channels = model_cfg["in_channels"]
    pos_emb = GridEmbedding2D(
        in_channels=in_channels,
        grid_boundaries=model_cfg["grid_boundaries"],
    ).to(device)

    tfno_kwargs = {
        "n_modes": (model_cfg["modes"], model_cfg["modes"]),
        "in_channels": in_channels,
        "out_channels": model_cfg["out_channels"],
        "hidden_channels": model_cfg["hidden_channels"],
        "rank": model_cfg["rank"],
        "n_layers": model_cfg["n_layers"],
        "lifting_channel_ratio": model_cfg["lifting_channel_ratio"],
        "projection_channel_ratio": model_cfg["projection_channel_ratio"],
        "positional_embedding": pos_emb,
    }

    model = TFNO(**tfno_kwargs).to(device)

    return model


def _update_entry(entry, updates):
    for key, value in updates.items():
        if value is None:
            continue
        if key in ("model", "physics", "normalization") and isinstance(value, dict):
            entry.setdefault(key, {})
            entry[key].update(value)
        else:
            entry[key] = value
    return entry


def _checkpoint_from_url(entry):
    url = entry.get("download_url", "")
    if url == "":
        return ""
    file_name = os.path.basename(url.split("?")[0])
    if file_name == "":
        file_name = entry.get("type", "neural_operator") + ".pth"
    return os.path.join(os.path.expanduser("~"), ".cache", "neural_operators", "checkpoints", file_name)


def _download_checkpoint(url, checkpoint):
    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    urllib.request.urlretrieve(url, checkpoint)


def _load_checkpoint(model, entry, device="cpu", base_dir=None, require_checkpoint=True, strict=True):
    checkpoint = _resolve_checkpoint(entry, base_dir)
    download_url = entry.get("download_url", "")

    if checkpoint == "" and download_url != "":
        checkpoint = _checkpoint_from_url(entry)
        entry["checkpoint"] = checkpoint

    if checkpoint != "":
        if not os.path.exists(checkpoint):
            if download_url != "":
                _download_checkpoint(download_url, checkpoint)
            else:
                raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
        state_dict = torch.load(checkpoint, map_location=device, weights_only=False)
        if isinstance(state_dict, torch.nn.Module):
            state_dict = state_dict.state_dict()
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict, strict=strict)
    elif require_checkpoint:
        raise ValueError(
            f"No checkpoint is configured for model '{entry.get('type', entry.get('name', ''))}'. "
            "Fill the model registry or set require_checkpoint=false."
        )
    return model


def _load_operator_from_entry(entry, device="cpu", base_dir=None, require_checkpoint=True, strict=True):
    model = _build_tfno_from_entry(entry, device=device)
    model = _load_checkpoint(
        model,
        entry,
        device=device,
        base_dir=base_dir,
        require_checkpoint=require_checkpoint,
        strict=strict,
    )

    model.eval()
    return model


class NeuralOperatorModel:
    def __init__(
        self,
        type,
        registry_file=None,
        checkpoint=None,
        download_url=None,
        device="cpu",
        base_dir=None,
        require_checkpoint=True,
        strict=True,
        **overrides,
    ):
        self.type = type
        self.registry_file = registry_file
        self.device = device
        self.base_dir = base_dir
        self.require_checkpoint = require_checkpoint
        self.strict = strict
        self.torch_model = None

        registry = load_model_registry(registry_file, base_dir=base_dir)
        self.entry = _get_model_entry(registry, type)
        _update_entry(
            self.entry,
            {
                "checkpoint": checkpoint,
                "download_url": download_url,
                **overrides,
            },
        )
        self._load()

    def _load(self):
        if self.torch_model is not None:
            self.delete()
        self.torch_model = _load_operator_from_entry(
            self.entry,
            device=self.device,
            base_dir=self.base_dir,
            require_checkpoint=self.require_checkpoint,
            strict=self.strict,
        )
        return self.torch_model

    def update_model(self, **updates):
        self.entry = _update_entry(copy.deepcopy(self.entry), updates)
        self._load()
        return self

    def delete(self):
        if self.torch_model is not None:
            del self.torch_model
            self.torch_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def invert_initial_temperature(self, *args, **kwargs):
        from neural_operators.applications.inversion import invert_initial_temperature

        kwargs.setdefault("device", self.device)
        return invert_initial_temperature(self.torch_model, *args, **kwargs)


def model(
    type,
    registry_file=None,
    checkpoint=None,
    download_url=None,
    device="cpu",
    base_dir=None,
    require_checkpoint=True,
    strict=True,
    **overrides,
):
    return NeuralOperatorModel(
        type=type,
        registry_file=registry_file,
        checkpoint=checkpoint,
        download_url=download_url,
        device=device,
        base_dir=base_dir,
        require_checkpoint=require_checkpoint,
        strict=strict,
        **overrides,
    )
