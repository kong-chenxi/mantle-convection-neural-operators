# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import logging
import os

import numpy as np
import torch
from neuralop import H1Loss
from neuralop.layers.embeddings import GridEmbedding2D
from neuralop.models import TFNO
from torch.utils.data import Dataset, DataLoader


class ConvectionDataset(Dataset):
    def __init__(self, config, train=True, indices=None):
        data_cfg = config["data"]
        channels_cfg = data_cfg["channels"]

        data_loc = data_cfg["train_data_loc"] if train else data_cfg["eval_data_loc"]
        eval_size = data_cfg["eval_size"]
        train_size = data_cfg["train_size"]

        self.train = train
        self.eval_size = eval_size
        self.train_size = train_size
        self.input_channels = channels_cfg["input"]
        self.output_channels = channels_cfg["output"]

        self.arrays = {}
        self._load_channel_arrays(data_loc, self.input_channels + self.output_channels)

        data_vol = self._check_data_volume()
        self.Ny, self.Nx = self._find_grid_shape()

        total = train_size + eval_size
        if total > data_vol:
            raise ValueError(f"train_size+eval_size={total} exceeds data_vol={data_vol}")

        if indices is None:
            split_cfg = data_cfg.get("split", {"type": "sequential"})
            if split_cfg.get("type", "sequential") == "random":
                seed = split_cfg.get("seed", config.get("seed", 0))
                rng = np.random.default_rng(seed)
                indices = rng.permutation(data_vol)[:total]
            else:
                indices = np.arange(total)
        else:
            indices = np.asarray(indices)
            if indices.shape[0] != total:
                raise ValueError("Provided indices must have length train_size+eval_size")
        self.indices = indices

    def _load_channel_arrays(self, data_loc, channels):
        for channel in channels:
            self._load_one_array(data_loc, channel["file"])
            if "subtract" in channel:
                self._load_one_array(data_loc, channel["subtract"])
            if "divide_by" in channel and isinstance(channel["divide_by"], str):
                self._load_one_array(data_loc, channel["divide_by"])

    def _load_one_array(self, data_loc, file_name):
        if file_name not in self.arrays:
            self.arrays[file_name] = np.load(os.path.join(data_loc, file_name), mmap_mode="r")

    def _check_data_volume(self):
        data_vol = None
        for file_name, array in self.arrays.items():
            if array.ndim == 0:
                continue
            if data_vol is None:
                data_vol = array.shape[0]
            elif array.shape[0] != data_vol:
                raise ValueError(f"Data volume mismatch for {file_name}")
        if data_vol is None:
            raise ValueError("No sample-dependent arrays were loaded.")
        return data_vol

    def _find_grid_shape(self):
        for array in self.arrays.values():
            if array.ndim >= 3:
                return array.shape[1], array.shape[2]
        raise ValueError("At least one 3D field array is needed to define grid shape.")

    def __len__(self):
        return self.train_size if self.train else self.eval_size

    def __getitem__(self, idx):
        if self.train:
            sample_i = int(self.indices[self.eval_size + idx])
        else:
            sample_i = int(self.indices[idx])

        x_to_stack = []
        for channel in self.input_channels:
            x_to_stack.append(self._make_channel(channel, sample_i))
        data_x = np.stack(x_to_stack)

        y_to_stack = []
        for channel in self.output_channels:
            y_to_stack.append(self._make_channel(channel, sample_i))
        data_y = np.stack(y_to_stack)

        tensor_x = torch.from_numpy(data_x.astype(np.float32, copy=False))
        tensor_y = torch.from_numpy(data_y.astype(np.float32, copy=False))

        return {"x": tensor_x, "y": tensor_y}

    def _make_channel(self, channel, sample_i):
        data = self.arrays[channel["file"]][sample_i]

        if "subtract" in channel:
            data = data - self.arrays[channel["subtract"]][sample_i]

        if channel.get("transform", None) == "log10":
            data = np.log10(data)

        if "scale" in channel:
            data = data * channel["scale"]

        if "divide_by" in channel:
            divide_by = channel["divide_by"]
            if isinstance(divide_by, str):
                data = data / self.arrays[divide_by][sample_i]
            else:
                data = data / divide_by

        data = np.asarray(data, dtype=np.float32)

        if channel.get("broadcast_to_grid", False):
            grid_data = np.empty((self.Ny, self.Nx), dtype=np.float32)
            grid_data[:, :] = data
            data = grid_data

        if data.ndim != 2:
            raise ValueError(f"Channel {channel.get('name', channel['file'])} is not a 2D field.")

        return data


def build_tfno_model(config, device):
    model_cfg = config["model"]
    data_cfg = config["data"]

    in_channels = len(data_cfg["channels"]["input"])
    out_channels = len(data_cfg["channels"]["output"])

    if model_cfg.get("in_channels", in_channels) != in_channels:
        raise ValueError("model.in_channels does not match data input channels.")
    if model_cfg.get("out_channels", out_channels) != out_channels:
        raise ValueError("model.out_channels does not match data output channels.")

    pos_emb = GridEmbedding2D(
        in_channels=in_channels,
        grid_boundaries=model_cfg["grid_boundaries"],
    ).to(device)

    model = TFNO(
        n_modes=(model_cfg["modes"], model_cfg["modes"]),
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=model_cfg["hidden_channels"],
        n_layers=model_cfg["n_layers"],
        lifting_channel_ratio=model_cfg["lifting_channel_ratio"],
        projection_channel_ratio=model_cfg["projection_channel_ratio"],
        positional_embedding=pos_emb,
        rank=model_cfg["rank"],
    ).to(device)

    if model_cfg.get("restart", False):
        checkpoint = model_cfg["checkpoint"]
        model.load_state_dict(torch.load(checkpoint, map_location=device))

    return model


def l2loss(x, y, dim):
    loss = torch.norm(y - x, dim=dim).mean()
    return loss


def evaluate_losses(out, y_batch, h1loss, eval_metrics):
    loss_values = []
    for metric in eval_metrics:
        if metric == "h1":
            loss_values.append(h1loss(out, y_batch))
        elif metric == "l2":
            data_loss_l2 = 0.0
            for i in range(out.shape[1]):
                data_loss_l2 = data_loss_l2 + l2loss(out[:, i], y_batch[:, i], (1, 2))
            loss_values.append(data_loss_l2)
        else:
            raise ValueError(f"Unknown eval metric: {metric}")
    return loss_values


def train_data_driven(config):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

    seed = config.get("seed", None)
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    cuda_no = config["device"]["cuda_no"]
    device = torch.device("cuda:" + str(cuda_no) if torch.cuda.is_available() else "cpu")

    train_cfg = config["training"]
    output_cfg = config["output"]
    model_name = config["run_name"]
    model_loc = output_cfg["model_loc"]

    train_dataset = ConvectionDataset(config, train=True)
    eval_dataset = ConvectionDataset(config, train=False, indices=train_dataset.indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg.get("num_workers", 0),
        pin_memory=train_cfg.get("pin_memory", True),
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg.get("num_workers", 0),
        pin_memory=train_cfg.get("pin_memory", True),
    )

    model = build_tfno_model(config, device)

    h1loss = H1Loss(d=2)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=train_cfg["scheduler_milestones"],
        gamma=train_cfg["scheduler_gamma"],
    )

    epoch_number = train_cfg["epoch_number"]
    eval_metrics = train_cfg.get("eval_metrics", ["h1"])
    train_loss_record = np.zeros(epoch_number)
    if len(eval_metrics) == 1:
        eval_loss_record = np.zeros(epoch_number)
    else:
        eval_loss_record = np.zeros((epoch_number, len(eval_metrics)))

    for epoch in range(epoch_number):
        model.train()
        epoch_train_loss = 0.0
        epoch_eval_loss = np.zeros(len(eval_metrics))

        for batch_count, batch in enumerate(train_loader):
            optimizer.zero_grad()
            x_batch = batch["x"].to(device)
            y_batch = batch["y"].to(device)

            out = model(x_batch)
            data_loss = h1loss(out, y_batch)
            data_loss.backward()
            optimizer.step()

            logging.info(
                f"Epoch [{epoch}/{epoch_number}], "
                f"Batch [{batch_count}], "
                f"Total Loss: {data_loss.item():.8f}"
            )

            epoch_train_loss += data_loss.item()

        model.eval()
        with torch.no_grad():
            for batch_count, batch in enumerate(eval_loader):
                x_batch = batch["x"].to(device)
                y_batch = batch["y"].to(device)

                out = model(x_batch)
                loss_values = evaluate_losses(out, y_batch, h1loss, eval_metrics)
                for i, loss_value in enumerate(loss_values):
                    epoch_eval_loss[i] += loss_value.item()

        train_loss_record[epoch] = epoch_train_loss / len(train_loader)
        epoch_eval_loss = epoch_eval_loss / len(eval_loader)
        if len(eval_metrics) == 1:
            eval_loss_record[epoch] = epoch_eval_loss[0]
        else:
            eval_loss_record[epoch, :] = epoch_eval_loss

        if output_cfg.get("save_every_epoch", True):
            np.savez(os.path.join(model_loc, "train_loss_" + model_name + ".npz"), train_loss_record)
            eval_loss_name = output_cfg.get("eval_loss_name", "evaluate_loss")
            np.savez(os.path.join(model_loc, eval_loss_name + "_" + model_name + ".npz"), eval_loss_record)
            torch.save(model.state_dict(), os.path.join(model_loc, model_name + ".pth"))

        scheduler.step()

