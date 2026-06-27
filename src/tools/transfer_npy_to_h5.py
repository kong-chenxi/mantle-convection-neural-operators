# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: numerical reproducibility (`docs/numerical.yml`).

import logging
import os

import numpy as np
import underworld as uw


def _load_temperature_array(input_file):
    temp_mats = np.load(input_file)
    if len(temp_mats.shape) == 2:
        temp_mats = np.expand_dims(temp_mats, axis=0)
    if len(temp_mats.shape) != 3:
        raise ValueError(f"Expected a 2D or 3D temperature array, got shape {temp_mats.shape}")
    return temp_mats


def _resolve_path(path, base_dir):
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir, path)


def _make_output_name(output_dir, pattern, input_file, init_temp_name, sample_index, local_index):
    input_stem = os.path.splitext(os.path.basename(input_file))[0]
    file_name = pattern.format(
        init_temp_name=init_temp_name,
        input_stem=input_stem,
        sample_index=sample_index,
        local_index=local_index,
    )
    return os.path.join(output_dir, file_name)


def _check_file_name_pattern(file_name_pattern, sample_count):
    if sample_count > 1 and "{sample_index}" not in file_name_pattern:
        logging.warning(
            "The input array has multiple samples, but file_name_pattern does not "
            "contain {sample_index}. Changing it to {init_temp_name}_no{sample_index}.h5."
        )
        return "{init_temp_name}_no{sample_index}.h5"
    return file_name_pattern


def _sample_index_for_output(sample_index, sample_count):
    return sample_index


def transfer_npy_to_h5(config):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

    input_cfg = config["input"]
    output_cfg = config["output"]
    mesh_cfg = config.get("mesh", {})
    data_cfg = config.get("data", {})
    base_dir = config.get("_repo_root", os.getcwd())

    input_file = _resolve_path(input_cfg["file"], base_dir)
    output_dir = _resolve_path(output_cfg["dir"], base_dir)
    input_stem = os.path.splitext(os.path.basename(input_file))[0]
    init_temp_name = output_cfg.get("init_temp_name", input_stem)
    file_name_pattern = output_cfg.get("file_name_pattern", "{init_temp_name}_no{sample_index}.h5")

    temp_mats = _load_temperature_array(input_file)
    file_name_pattern = _check_file_name_pattern(file_name_pattern, temp_mats.shape[0])

    start_index = data_cfg.get("start_index", 0)
    count = data_cfg.get("count", temp_mats.shape[0] - start_index)
    end_index = start_index + count
    if start_index < 0 or end_index > temp_mats.shape[0]:
        raise ValueError("Requested sample range is outside the input array.")

    if data_cfg.get("forcing_side_wall_periodic_bc", False):
        temp_mats[:, :, 0] = temp_mats[:, :, -1]

    sample_Nz, sample_Nx = temp_mats.shape[1], temp_mats.shape[2]
    Elx = mesh_cfg.get("Elx", sample_Nx - 1)
    Elz = mesh_cfg.get("Elz", sample_Nz - 1)
    Nx = Elx + 1
    Nz = Elz + 1

    if sample_Nx != Nx or sample_Nz != Nz:
        raise ValueError(
            f"Input array grid is ({sample_Nz}, {sample_Nx}), "
            f"but mesh grid is ({Nz}, {Nx})."
        )

    boxLength = mesh_cfg.get("boxLength", 2.0)
    boxHeight = mesh_cfg.get("boxHeight", 1.0)
    periodic_x = mesh_cfg.get("periodic_x", False)

    mesh = uw.mesh.FeMesh_Cartesian(
        elementType=("Q1/dQ0"),
        elementRes=(Elx, Elz),
        minCoord=(0.0, 0.0),
        maxCoord=(boxLength, boxHeight),
        periodic=[periodic_x, False],
    )
    temperatureField = mesh.add_variable(nodeDofCount=1)

    reverse_vertical = data_cfg.get("reverse_vertical", False)

    os.makedirs(output_dir, exist_ok=True)
    saved_files = []

    for sample_index in range(start_index, end_index):
        local_i = sample_index - start_index
        output_sample_index = _sample_index_for_output(sample_index, temp_mats.shape[0])
        for i in range(Nz):
            for j in range(Nx):
                index = i * Nx + j
                if reverse_vertical:
                    temperatureField.data[index] = np.squeeze(temp_mats[sample_index, Nz - 1 - i, j])
                else:
                    temperatureField.data[index] = np.squeeze(temp_mats[sample_index, i, j])

        title = _make_output_name(
            output_dir, file_name_pattern, input_file, init_temp_name, output_sample_index, local_i
        )
        temperatureField.save(title)
        saved_files.append(title)
        logging.info(f"Saved {title}")

    return saved_files
