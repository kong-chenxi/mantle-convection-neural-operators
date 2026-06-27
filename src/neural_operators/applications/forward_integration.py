# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import torch


def _as_batched_temperature(temperature, device=None):
    if not torch.is_tensor(temperature):
        temperature = torch.as_tensor(temperature)
    temperature = temperature.to(torch.float32)
    if device is not None:
        temperature = temperature.to(device)

    if temperature.ndim == 2:
        temperature = temperature.unsqueeze(0)
    if temperature.ndim != 3:
        raise ValueError("temperature should have shape (Ny, Nx) or (batch, Ny, Nx)")
    return temperature


def enforce_temperature_boundary_conditions(temperature):
    temperature = temperature.clone()
    temperature[..., 0, :] = 1.0
    temperature[..., -1, :] = 0.0
    temperature[..., :, -1] = temperature[..., :, 0]
    return temperature


def _make_rayleigh_channel(temperature, rayleigh_number):
    if rayleigh_number is None:
        raise ValueError("rayleigh_number is needed for variable-Rayleigh forward integration.")
    if not torch.is_tensor(rayleigh_number):
        rayleigh_number = torch.as_tensor(rayleigh_number, device=temperature.device)
    rayleigh_number = rayleigh_number.to(torch.float32).to(temperature.device)
    if rayleigh_number.ndim == 0:
        rayleigh_number = rayleigh_number.repeat(temperature.shape[0])
    log_ra = torch.log10(rayleigh_number).view(-1, 1, 1)
    return log_ra.expand(-1, temperature.shape[-2], temperature.shape[-1])


def make_operator_input(temperature, entry, rayleigh_number=None):
    operator_type = entry.get("operator_type", "fixed_rayleigh_forward")
    if operator_type == "variable_rayleigh_forward":
        ra_channel = _make_rayleigh_channel(temperature, rayleigh_number)
        return torch.stack([ra_channel, temperature], dim=1)
    return temperature.unsqueeze(1)


def operator_step(model, temperature, entry, rayleigh_number=None, enforce_bc=True, clamp_temperature=False):
    device = next(model.parameters()).device
    temperature = _as_batched_temperature(temperature, device=device)
    if enforce_bc:
        temperature = enforce_temperature_boundary_conditions(temperature)

    x = make_operator_input(temperature, entry, rayleigh_number=rayleigh_number)
    out = model(x)

    operator_type = entry.get("operator_type", "fixed_rayleigh_forward")
    norm_cfg = entry.get("normalization", {})
    temp_scale = norm_cfg.get("temperature_increment_scale", 10.0)

    if operator_type in ["fixed_rayleigh_forward", "variable_rayleigh_forward", "reverse_convection"]:
        new_temperature = temperature + out[:, 0] / temp_scale
        if enforce_bc:
            new_temperature = enforce_temperature_boundary_conditions(new_temperature)
        if clamp_temperature:
            new_temperature = torch.clamp(new_temperature, min=0.0, max=1.0)
        return new_temperature, out

    if operator_type == "stokes_pino":
        return temperature, out

    raise ValueError(f"Unknown operator_type: {operator_type}")


def integrate_forward_operator(
    model,
    temperature,
    entry,
    n_steps,
    rayleigh_number=None,
    enforce_bc=True,
    clamp_temperature=False,
    save_velocity=True,
):
    temperature = _as_batched_temperature(temperature, device=next(model.parameters()).device)

    temp_record = []
    ux_record = []
    uz_record = []

    current_temp = temperature
    for _ in range(n_steps):
        temp_record.append(current_temp.detach().clone())
        current_temp, out = operator_step(
            model,
            current_temp,
            entry,
            rayleigh_number=rayleigh_number,
            enforce_bc=enforce_bc,
            clamp_temperature=clamp_temperature,
        )
        if save_velocity and out.shape[1] >= 3:
            ux_record.append(out[:, 1].detach().clone())
            uz_record.append(out[:, 2].detach().clone())

    temp_record = torch.stack(temp_record, dim=1)
    result = {"temperature": temp_record, "final_temperature": current_temp.detach().clone()}

    if save_velocity and ux_record:
        result["ux"] = torch.stack(ux_record, dim=1)
        result["uz"] = torch.stack(uz_record, dim=1)

    return result
