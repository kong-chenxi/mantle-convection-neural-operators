# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import logging
import os

import numpy as np
import torch
from neuralop.layers.embeddings import GridEmbedding2D
from neuralop.models import TFNO
from torch.utils.data import DataLoader

from physics.stokes_losses import formulate_stokes_pino_loss, make_stokes_grid


def make_temperature_loader(config, train=True):
    data_cfg = config["data"]
    train_cfg = config["training"]

    data_loc = data_cfg["train_data_loc"]
    input_file = os.path.join(data_loc, data_cfg["input_temp_file"])
    input_channel_temp_array = np.load(input_file)

    if data_cfg.get("shuffle_input_array", True):
        np.random.shuffle(input_channel_temp_array)

    if train:
        sample_size = data_cfg["physics_training_data_size"]
        offset = 0
        batch_size = train_cfg["batch_size"]
        shuffle = True
    else:
        sample_size = data_cfg["evaluation_data_size"]
        offset = data_cfg.get("evaluation_offset", 110000)
        batch_size = train_cfg.get("eval_batch_size", train_cfg["batch_size"])
        shuffle = False

    sample_list = [None] * sample_size

    for i in range(sample_size):
        x_to_stack = []
        x_to_stack.append(np.squeeze(input_channel_temp_array[offset + i, :, :]))
        data_x = np.stack(x_to_stack)

        tensor_x = torch.tensor(data_x, requires_grad=False)
        tensor_x = tensor_x.to(torch.float32)
        sample_list[i] = {"x": tensor_x}

    filtered_samples = [sample for sample in sample_list if sample is not None]

    loader = DataLoader(
        filtered_samples,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=train_cfg.get("num_workers", 0),
        pin_memory=train_cfg.get("pin_memory", True),
        persistent_workers=False,
    )

    return loader


def build_stokes_model(config, device):
    model_cfg = config["model"]

    pos_emb = GridEmbedding2D(
        in_channels=model_cfg.get("in_channels", 1),
        grid_boundaries=model_cfg["grid_boundaries"],
    ).to(device)

    model = TFNO(
        n_modes=(model_cfg["modes"], model_cfg["modes"]),
        in_channels=model_cfg.get("in_channels", 1),
        out_channels=model_cfg.get("out_channels", 3),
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


def train_stokes_pino(config):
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

    physics_train_loader = make_temperature_loader(config, train=True)
    eval_loader = make_temperature_loader(config, train=False)

    model = build_stokes_model(config, device)
    grid = make_stokes_grid(config, device)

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

    train_loss_record = np.zeros(epoch_number)
    train_continuity_loss_record = np.zeros(epoch_number)
    train_momentum_loss_x_record = np.zeros(epoch_number)
    train_momentum_loss_y_record = np.zeros(epoch_number)
    train_normal_loss_record = np.zeros(epoch_number)
    train_fsc_loss_record = np.zeros(epoch_number)
    train_pdc_loss_record = np.zeros(epoch_number)

    eval_loss_record = np.zeros(epoch_number)
    eval_continuity_loss_record = np.zeros(epoch_number)
    eval_momentum_loss_x_record = np.zeros(epoch_number)
    eval_momentum_loss_y_record = np.zeros(epoch_number)
    eval_normal_loss_record = np.zeros(epoch_number)
    eval_fsc_loss_record = np.zeros(epoch_number)
    eval_pdc_loss_record = np.zeros(epoch_number)

    for epoch in range(epoch_number):
        epoch_train_loss = 0.0
        epoch_train_continuity_loss = 0.0
        epoch_train_momentum_loss_x = 0.0
        epoch_train_momentum_loss_y = 0.0
        epoch_train_normal_loss = 0.0
        epoch_train_fsc_loss = 0.0
        epoch_train_pdc_loss = 0.0

        epoch_eval_loss = 0.0
        epoch_eval_continuity_loss = 0.0
        epoch_eval_momentum_loss_x = 0.0
        epoch_eval_momentum_loss_y = 0.0
        epoch_eval_normal_loss = 0.0
        epoch_eval_fsc_loss = 0.0
        epoch_eval_pdc_loss = 0.0

        for batch_count, batch in enumerate(physics_train_loader):
            model.train()
            x_batch = batch["x"].to(device)

            out = model(x_batch)
            ux = out[:, 0]
            uy = out[:, 1]
            p = out[:, 2]

            losses = formulate_stokes_pino_loss(ux, uy, p, x_batch[:, 0], config, grid)
            momentum_loss_x, momentum_loss_y, continuity_loss, fsc_loss, normal_loss, pdc_loss = losses

            batch_loss = (
                continuity_loss
                + momentum_loss_x
                + momentum_loss_y
                + fsc_loss
                + normal_loss
                + pdc_loss
            )

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()

            logging.info(
                f"Epoch [{epoch}/{epoch_number}], Batch [{batch_count}], "
                f"Total Loss: {batch_loss.item():.8f}, "
                f"Continuity Loss: {continuity_loss.item():.8f}, "
                f"Momentum x Loss: {momentum_loss_x.item():.8f}, "
                f"Momentum y Loss: {momentum_loss_y.item():.8f}, "
                f"FSC Loss: {fsc_loss.item():.8f}, "
                f"P Normal Loss: {normal_loss.item():.8f}, "
                f"PDC Loss: {pdc_loss.item():.8f}"
            )

            epoch_train_loss += batch_loss.item()
            epoch_train_continuity_loss += continuity_loss.item()
            epoch_train_momentum_loss_x += momentum_loss_x.item()
            epoch_train_momentum_loss_y += momentum_loss_y.item()
            epoch_train_fsc_loss += fsc_loss.item()
            epoch_train_normal_loss += normal_loss.item()
            epoch_train_pdc_loss += pdc_loss.item()

        with torch.no_grad():
            for batch_count, batch in enumerate(eval_loader):
                model.eval()
                x_batch = batch["x"].to(device)

                out = model(x_batch)
                ux = out[:, 0]
                uy = out[:, 1]
                p = out[:, 2]

                losses = formulate_stokes_pino_loss(ux, uy, p, x_batch[:, 0], config, grid)
                momentum_loss_x, momentum_loss_y, continuity_loss, fsc_loss, normal_loss, pdc_loss = losses

                batch_loss = (
                    continuity_loss
                    + momentum_loss_x
                    + momentum_loss_y
                    + fsc_loss
                    + normal_loss
                    + pdc_loss
                )

                logging.info(
                    f"Epoch [{epoch}/{epoch_number}], "
                    f"Batch [{batch_count}], Batch Loss: {batch_loss.item():.8f}"
                )

                epoch_eval_loss += batch_loss.item()
                epoch_eval_continuity_loss += continuity_loss.item()
                epoch_eval_momentum_loss_x += momentum_loss_x.item()
                epoch_eval_momentum_loss_y += momentum_loss_y.item()
                epoch_eval_fsc_loss += fsc_loss.item()
                epoch_eval_normal_loss += normal_loss.item()
                epoch_eval_pdc_loss += pdc_loss.item()

        train_loss_record[epoch] = epoch_train_loss / len(physics_train_loader)
        train_continuity_loss_record[epoch] = epoch_train_continuity_loss / len(physics_train_loader)
        train_momentum_loss_x_record[epoch] = epoch_train_momentum_loss_x / len(physics_train_loader)
        train_momentum_loss_y_record[epoch] = epoch_train_momentum_loss_y / len(physics_train_loader)
        train_fsc_loss_record[epoch] = epoch_train_fsc_loss / len(physics_train_loader)
        train_normal_loss_record[epoch] = epoch_train_normal_loss / len(physics_train_loader)
        train_pdc_loss_record[epoch] = epoch_train_pdc_loss / len(physics_train_loader)

        eval_loss_record[epoch] = epoch_eval_loss / len(eval_loader)
        eval_continuity_loss_record[epoch] = epoch_eval_continuity_loss / len(eval_loader)
        eval_momentum_loss_x_record[epoch] = epoch_eval_momentum_loss_x / len(eval_loader)
        eval_momentum_loss_y_record[epoch] = epoch_eval_momentum_loss_y / len(eval_loader)
        eval_fsc_loss_record[epoch] = epoch_eval_fsc_loss / len(eval_loader)
        eval_normal_loss_record[epoch] = epoch_eval_normal_loss / len(eval_loader)
        eval_pdc_loss_record[epoch] = epoch_eval_pdc_loss / len(eval_loader)

        np.savez(
            os.path.join(model_loc, "train_loss_" + model_name + ".npz"),
            train_loss_record,
            train_continuity_loss_record,
            train_momentum_loss_x_record,
            train_momentum_loss_y_record,
            train_normal_loss_record,
            train_fsc_loss_record,
            train_pdc_loss_record,
        )
        np.savez(
            os.path.join(model_loc, "eval_loss_" + model_name + ".npz"),
            eval_loss_record,
            eval_continuity_loss_record,
            eval_momentum_loss_x_record,
            eval_momentum_loss_y_record,
            eval_normal_loss_record,
            eval_fsc_loss_record,
            eval_pdc_loss_record,
        )
        torch.save(model.state_dict(), os.path.join(model_loc, model_name + ".pth"))

        scheduler.step()
