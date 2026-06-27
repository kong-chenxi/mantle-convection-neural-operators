# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import logging
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AutoDiffTemperature(nn.Module):
    def __init__(self, forward_model, temp_init, Nx, Ny, device):
        super().__init__()
        self.forward_model = forward_model
        self.Nx = Nx
        self.Ny = Ny
        self.device = device
        self.temp_init = temp_init.to(torch.float32)
        self.temp = nn.Parameter(temp_init.clone().detach().to(torch.float32), requires_grad=True)

    def make_temperature(self):
        first_row = torch.ones(1, self.Nx).to(self.device)
        last_row = torch.zeros(1, self.Nx).to(self.device)
        return torch.cat([first_row, self.temp + 0.5, last_row], dim=0)

    def forward(self, fw_step=2):
        velo_rec = torch.zeros((fw_step, self.Nx)).to(self.device).to(torch.float32)

        conv_temp = self.make_temperature().unsqueeze(0).unsqueeze(0)
        conv_out = torch.zeros((1, 3, self.Ny, self.Nx)).to(self.device)

        for i in range(fw_step):
            if i > 0:
                conv_temp = conv_out[:, 0, :, :].unsqueeze(1) / 10.0 + conv_temp

            conv_out = self.forward_model(conv_temp)
            velo_rec[i, :] = conv_out[0, 1, self.Ny - 1, :]

            if i == fw_step - 2:
                final_temp = (conv_out[0, 0, :, :] / 10.0 + conv_temp).squeeze(0).squeeze(0)

        return final_temp, velo_rec


def laplacian_smoothing(tensor):
    laplacian_kernel = torch.tensor(
        [
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0],
        ]
    ).float().unsqueeze(0).unsqueeze(0).to(tensor.device)

    tensor = tensor.unsqueeze(0).unsqueeze(0)
    tensor_padded = torch.cat([tensor[:, :, :, -1].unsqueeze(3), tensor, tensor[:, :, :, 0].unsqueeze(3)], dim=3)

    zero_row = torch.zeros(tensor_padded[:, :, 0, :].unsqueeze(2).shape).to(tensor.device)
    one_row = torch.ones(tensor_padded[:, :, -1, :].unsqueeze(2).shape).to(tensor.device)
    tensor_padded = torch.cat([one_row, tensor_padded, zero_row], dim=2)

    laplacian = F.conv2d(tensor_padded, laplacian_kernel)
    return laplacian.squeeze()


def invert_initial_temperature(
    forward_model,
    fw_step,
    present_temp=None,
    surface_vx_profile=None,
    epoch_autograd=100000,
    storage_spacing=500,
    learning_rate=5e-4,
    velocity_loss_weight=2.5e-1,
    smoothing_weight=1e-5,
    damping_weight=2e-8,
    device="cpu",
    temp_init=None,
    save_file=None,
):
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s:%(message)s")

    forward_model.eval()
    for param in forward_model.parameters():
        param.requires_grad = False

    if present_temp is not None:
        present_temp = np.asarray(present_temp)
        Ny, Nx = present_temp.shape
    elif temp_init is not None:
        temp_init = np.asarray(temp_init)
        Ny, Nx = temp_init.shape[0] + 2, temp_init.shape[1]
    elif surface_vx_profile is not None:
        surface_vx_profile = np.asarray(surface_vx_profile)
        Nx = surface_vx_profile.shape[-1]
        Ny = Nx
    else:
        raise ValueError("present_temp, surface_vx_profile, or temp_init is needed to define the inversion grid.")

    if temp_init is None:
        temp_init = torch.zeros((Ny - 2, Nx)).to(device)
    else:
        temp_init = torch.tensor(temp_init).to(device)

    inversion = AutoDiffTemperature(forward_model, temp_init, Nx, Ny, device).to(device)

    optimizer = torch.optim.Adam(
        inversion.parameters(),
        lr=learning_rate,
        weight_decay=0,
    )
    criterion = nn.MSELoss()

    loss_rec = np.zeros((5, epoch_autograd))
    storage_size = int(epoch_autograd / storage_spacing)
    temp_after_rev = np.zeros((storage_size, Ny, Nx))
    velo_after_rev = np.zeros((storage_size, fw_step, Nx))
    final_temp_rec = np.zeros((storage_size, Ny, Nx))

    if present_temp is not None:
        temp_evo_true_tensor = torch.tensor(present_temp).to(device).to(torch.float32)
    else:
        temp_evo_true_tensor = None

    if surface_vx_profile is not None:
        velo_true_tensor = torch.tensor(surface_vx_profile).to(device).to(torch.float32)
    else:
        velo_true_tensor = None

    zero_tensor_smoothing = None
    zero_tensor_damping = None

    for i in range(epoch_autograd):
        if i % 10 == 0:
            print(i)

        if i % storage_spacing == 0:
            temp_after_rev[int(i // storage_spacing), :, :] = inversion.make_temperature().detach().cpu().numpy()

        optimizer.zero_grad()
        outtemp, velo_rec = inversion.forward(fw_step=fw_step)

        if i % storage_spacing == 0:
            velo_after_rev[int(i // storage_spacing), :, :] = velo_rec.detach().cpu().numpy()
            final_temp_rec[int(i // storage_spacing), :, :] = outtemp.detach().cpu().numpy()

        smoothing_term = torch.norm(laplacian_smoothing(inversion.make_temperature()))
        damping_term = torch.norm(inversion.temp)

        if i == 0:
            zero_tensor_smoothing = torch.zeros_like(smoothing_term)
            zero_tensor_damping = torch.zeros_like(damping_term)

        if temp_evo_true_tensor is not None:
            temp_loss = criterion(outtemp, temp_evo_true_tensor)
        else:
            temp_loss = torch.zeros((), device=device)

        if velo_true_tensor is not None:
            velo_loss = velocity_loss_weight * criterion(velo_rec, velo_true_tensor) / fw_step
        else:
            velo_loss = torch.zeros((), device=device)

        regu_loss = smoothing_weight * criterion(smoothing_term, zero_tensor_smoothing)
        damping_loss = damping_weight * criterion(damping_term, zero_tensor_damping)

        loss = temp_loss + velo_loss + regu_loss + damping_loss

        loss_rec[0, i] = loss.item()
        loss_rec[1, i] = temp_loss.item()
        loss_rec[2, i] = velo_loss.item()
        loss_rec[3, i] = regu_loss.item()
        loss_rec[4, i] = damping_loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        logging.info(
            f"Epoch [{i}/{epoch_autograd}], "
            f"Temp Loss: {loss_rec[1, i]:.8f}, "
            f"Velo Loss: {loss_rec[2, i]:.8f}, "
            f"Regu Loss: {loss_rec[3, i]:.8f}, "
            f"Damping Loss: {loss_rec[4, i]:.8f}, "
            f"Total Loss: {loss_rec[0, i]:.8f}"
        )

        if save_file is not None and i % storage_spacing == 0:
            output_dir = os.path.dirname(save_file)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            np.savez(save_file, loss_rec, temp_after_rev, velo_after_rev, final_temp_rec)

    if save_file is not None:
        np.savez(save_file, loss_rec, temp_after_rev, velo_after_rev, final_temp_rec)

    return {
        "loss_rec": loss_rec,
        "temp_after_rev": temp_after_rev,
        "velo_after_rev": velo_after_rev,
        "final_temp_rec": final_temp_rec,
        "final_initial_temperature": inversion.make_temperature().detach().cpu().numpy(),
    }
