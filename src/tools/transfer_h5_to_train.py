# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: numerical reproducibility (`docs/numerical.yml`).

import logging
import os

import h5py
import numpy as np


def _resolve_path(path, base_dir):
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir, path)


def _read_uw_h5(file_name, Nz, Nx, output_num=None):
    with h5py.File(file_name, "r") as file:
        file_data = file["data"][()]

    data = np.asarray(file_data)
    node_num = Nz * Nx
    if data.size % node_num != 0:
        raise ValueError(f"Cannot reshape {file_name}; data size is not divisible by Nz*Nx.")

    stored_num = data.size // node_num
    if output_num is None:
        output_num = stored_num
    else:
        output_num = min(output_num, stored_num)

    data = data.reshape(Nz, Nx, stored_num)
    return data[:, :, :output_num].transpose(2, 0, 1)


def _check_flag(flip_flag, ts, gap, mode):
    if mode == "none":
        return True
    if mode == "window":
        return np.all(flip_flag[ts - gap + 1 : ts + 1] != 0)
    return flip_flag[ts] != 0


def transfer_h5_to_train(config):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

    base_dir = config.get("_repo_root", os.getcwd())
    input_cfg = config["input"]
    grid_cfg = config["grid"]
    pair_cfg = config.get("pairing", {})
    output_cfg = config["output"]

    output_location = _resolve_path(input_cfg["uw_output_location"], base_dir)
    h5_loc = os.path.join(output_location, input_cfg.get("h5_dir", "h5file"))
    npy_loc = os.path.join(output_location, input_cfg.get("npy_dir", "npyfile"))

    start_no = input_cfg.get("start_no", 0)
    data_vol = input_cfg.get("data_vol", 1)

    Elx = grid_cfg.get("Elx", 256)
    Elz = grid_cfg.get("Elz", 256)
    Nx = Elx + 1
    Nz = Elz + 1
    output_num = grid_cfg.get("output_num", None)

    gap = pair_cfg.get("gap", 5)
    flag_check = pair_cfg.get("flag_check", "current")

    save_label_file1 = input_cfg.get("temperature_name", "lab_temp")
    save_label_file3 = input_cfg.get("velocity_x_name", "lab_velo1")
    save_label_file9 = input_cfg.get("velocity_z_name", "lab_velo2")
    save_feature_file4 = input_cfg.get("ra_name", "fea_ra")
    save_aux_file1 = input_cfg.get("state_flag_name", "output_state_flag")

    save_train_file1 = "train_gap" + str(gap) + "_input_temp.npy"
    save_train_file2 = "train_gap" + str(gap) + "_output_temp.npy"
    save_train_file3 = "train_gap" + str(gap) + "_output_velo1.npy"
    save_train_file4 = "train_gap" + str(gap) + "_output_velo2.npy"
    save_train_file5 = "train_gap" + str(gap) + "_input_ra.npy"

    input_channel_temp = []
    input_channel_ra = []
    output_channel_temp = []
    output_channel_velo1 = []
    output_channel_velo2 = []

    for no in range(data_vol):
        all_no = start_no + no

        temp_file = os.path.join(h5_loc, save_label_file1 + "_no" + str(all_no) + ".h5")
        velo1_file = os.path.join(h5_loc, save_label_file3 + "_no" + str(all_no) + ".h5")
        velo2_file = os.path.join(h5_loc, save_label_file9 + "_no" + str(all_no) + ".h5")
        flag_file = os.path.join(npy_loc, save_aux_file1 + "_no" + str(all_no) + ".npy")
        ra_file = os.path.join(npy_loc, save_feature_file4 + "_no" + str(all_no) + ".npy")

        needed_files = [temp_file, velo1_file, velo2_file, flag_file, ra_file]
        missing_files = [file_name for file_name in needed_files if not os.path.exists(file_name)]
        if missing_files:
            logging.warning(f"Skip no{all_no}; missing files: {missing_files}")
            continue

        flip_flag = np.load(flag_file)
        Ra = np.squeeze(np.load(ra_file))

        output_temp = _read_uw_h5(temp_file, Nz, Nx, output_num)
        output_velo1 = _read_uw_h5(velo1_file, Nz, Nx, output_num)
        output_velo2 = _read_uw_h5(velo2_file, Nz, Nx, output_num)

        case_output_num = min(output_temp.shape[0], output_velo1.shape[0], output_velo2.shape[0], flip_flag.shape[0])

        ts = 0
        while ts < case_output_num:
            if ts >= gap:
                if _check_flag(flip_flag, ts, gap, flag_check):
                    output_channel_temp.append(output_temp[ts, :, :].copy())
                    input_channel_ra.append(Ra)
                    output_channel_velo1.append(output_velo1[ts - gap, :, :].copy())
                    output_channel_velo2.append(output_velo2[ts - gap, :, :].copy())
                    input_channel_temp.append(output_temp[ts - gap, :, :].copy())
                    ts = ts + gap
                    continue
            ts = ts + 1

        logging.info(f"Read no{all_no} correctly")

    input_channel_temp_array = np.array(input_channel_temp)
    output_channel_temp_array = np.array(output_channel_temp)
    output_channel_velo1_array = np.array(output_channel_velo1)
    output_channel_velo2_array = np.array(output_channel_velo2)
    input_channel_ra_array = np.array(input_channel_ra)

    train_loc = _resolve_path(output_cfg["training_data_dir"], base_dir)
    os.makedirs(train_loc, exist_ok=True)

    np.save(os.path.join(train_loc, save_train_file1), input_channel_temp_array)
    np.save(os.path.join(train_loc, save_train_file2), output_channel_temp_array)
    np.save(os.path.join(train_loc, save_train_file3), output_channel_velo1_array)
    np.save(os.path.join(train_loc, save_train_file4), output_channel_velo2_array)
    np.save(os.path.join(train_loc, save_train_file5), input_channel_ra_array)

    logging.info(f"Saved {input_channel_temp_array.shape[0]} training pairs to {train_loc}")
    return train_loc
