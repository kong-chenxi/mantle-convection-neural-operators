# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import logging
import multiprocessing as mp
import os

import numpy as np
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator

try:
    import gstools as gs
except ImportError:
    gs = None

try:
    from scipy.interpolate import interp2d
except ImportError:
    interp2d = None


def _interp2d_cubic(a, Elx, Elz, Elx_intp, Elz_intp):
    x = np.arange(Elx + 1)
    z = np.arange(Elz + 1)
    x_new = np.linspace(0, Elx, Elx_intp + 1)
    z_new = np.linspace(0, Elz, Elz_intp + 1)

    if interp2d is not None:
        try:
            interp_func = interp2d(x, z, a, kind="cubic")
            return interp_func(x_new, z_new)
        except NotImplementedError:
            pass

    interp_func = RectBivariateSpline(z, x, a, kx=3, ky=3)
    return interp_func(z_new, x_new)


def _interp2d_linear(a, Elx, Elz, Elx_intp, Elz_intp):
    if Elx == Elx_intp and Elz == Elz_intp:
        return a

    x = np.linspace(0, 1, Elx + 1)
    z = np.linspace(0, 1, Elz + 1)
    x_new = np.linspace(0, 1, Elx_intp + 1)
    z_new = np.linspace(0, 1, Elz_intp + 1)

    interp_func = RegularGridInterpolator((z, x), a, method="linear")
    Z_new, X_new = np.meshgrid(z_new, x_new, indexing="ij")

    return interp_func((Z_new, X_new))


def _interp_random_fields_linear(data, Elx, Elz, Elx_intp, Elz_intp):
    if Elx == Elx_intp and Elz == Elz_intp:
        return data

    data_intp = np.zeros((data.shape[0], Elz_intp + 1, Elx_intp + 1))
    for i in range(data.shape[0]):
        data_intp[i, :, :] = _interp2d_linear(data[i, :, :], Elx, Elz, Elx_intp, Elz_intp)

    return data_intp


def generate_gaussian(data_vol, Elx, Elz, Elx_intp, Elz_intp, length_scale, anis=0.5):
    tempMin = 0.0
    tempMax = 1.0
    Nx = Elx + 1
    Nz = Elz + 1
    N = data_vol

    num_points = Nx * Nz

    x = np.linspace(0, 1, Nx)
    z = np.linspace(0, 1, Nz)

    K = np.zeros((num_points, num_points))

    for i1 in range(Nz):
        for j1 in range(Nx):
            p = (i1) * Nx + j1
            for i2 in range(Nz):
                for j2 in range(Nx):
                    q = (i2) * Nx + j2
                    K[p, q] = np.exp(
                        -(((x[j1] - x[j2]) / anis) ** 2 + ((z[i1] - z[i2]) * 1) ** 2)
                        / (2 * length_scale**2)
                    )
    K = K + 0.01 * np.eye(num_points)

    new_seq = np.zeros(num_points)
    for i in range(num_points):
        if i < num_points - 2 * Nx:
            new_seq[i] = i + Nx
        elif i >= num_points - 2 * Nx and i < num_points - Nx:
            new_seq[i] = i - (num_points - 2 * Nx)
        elif i >= num_points - 1 * Nx:
            new_seq[i] = i

    K_new = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(num_points):
            K_new[i, j] = K[int(new_seq[i]), int(new_seq[j])]

    dim_ax = num_points - 2 * Nx
    dim_ay = dim_ax
    dim_bx = 2 * Nx
    dim_by = dim_bx
    dim_cx = dim_ax
    dim_cy = dim_by

    K_new_inv = np.linalg.inv(K_new)
    A = np.zeros((dim_ay, dim_ax))
    K_A_inv = np.zeros((dim_ay, dim_ax))
    B = np.zeros((dim_by, dim_bx))
    C = np.zeros((dim_cy, dim_cx))
    K_C_inv = np.zeros((dim_cy, dim_cx))
    for i in range(dim_ay):
        for j in range(dim_ax):
            A[i, j] = K_new[i, j]
            K_A_inv[i, j] = K_new_inv[i, j]
    for i in range(dim_by):
        for j in range(dim_bx):
            B[i, j] = K_new[dim_ay + i, dim_ax + j]
    for i in range(dim_cy):
        for j in range(dim_cx):
            C[i, j] = K_new[dim_ay + i, j]
            K_C_inv[i, j] = K_new_inv[dim_ay + i, j]
    B_inv = np.linalg.inv(B)
    b_miu = np.ones((dim_by, 1))
    for i in range(dim_by):
        if i < Nx:
            b_miu[i, 0] = b_miu[i, 0] * 0
        else:
            b_miu[i, 0] = b_miu[i, 0] * 1
    K_A = np.linalg.inv(K_A_inv)
    miu_a = np.ones((dim_ay, 1)) * 0.5
    miu_ab = miu_a - np.dot(np.dot(np.linalg.inv(K_A_inv), K_C_inv.T), (b_miu - 0.5))

    K_bc = A - np.dot(np.dot(C.T, B_inv), C)

    miu_bc = np.dot(np.dot(C.T, B_inv), b_miu)

    l_mat = np.linalg.cholesky(K + 0.1 * np.eye(num_points))
    l_mat_bc = np.linalg.cholesky(K_bc + 0.01 * np.eye(num_points - 2 * Nx))

    coeff = np.random.randn(num_points - 2 * Nx, 1)

    sample_mats = np.zeros((N, Nz, Nx))

    for n in range(N):
        coeff = np.random.randn(num_points - 2 * Nx, 1)

        sample_mat = np.dot(l_mat_bc, coeff)
        sample_mat = np.zeros((num_points, 1))
        sampled_field = np.dot(l_mat_bc, coeff)
        sampled_field_max = np.max(np.abs(sampled_field))
        for i in range(num_points):
            if i < Nx:
                sample_mat[i, 0] = 0
            elif i >= num_points - Nx:
                sample_mat[i, 0] = 1
            else:
                sample_mat[i, 0] = sampled_field[i - Nx, 0] / (sampled_field_max * 2.0) + miu_ab[i - Nx, 0]

        for i in range(Nz):
            for j in range(Nx):
                sample_mats[n, i, j] = sample_mat[(i) * Nx + j, 0]
                if sample_mats[n, i, j] > tempMax:
                    sample_mats[n, i, j] = tempMax
                elif sample_mats[n, i, j] < tempMin:
                    sample_mats[n, i, j] = tempMin
        min_val1 = np.min(sample_mats[n, :, :])
        max_val1 = np.max(sample_mats[n, :, :])

    a = np.zeros((Elz + 1, Elx + 1))
    sample_intp_mats = np.zeros(((sample_mats.shape[0], Elz_intp + 1, Elx_intp + 1)))
    for n in range(N):
        a[:, :] = sample_mats[n, :, :]
        sample_intp_mats[n, :, :] = _interp2d_cubic(a, Elx, Elz, Elx_intp, Elz_intp)

    return sample_intp_mats


def _apply_side_wall_periodic_bc(data):
    data[:, :, 0] = data[:, :, -1]
    return data


def _apply_top_bottom_dirichlet_bc(data):
    data[:, 0, :] = 1.0
    data[:, -1, :] = 0.0
    return data


def _save_random_temperature_fields(config, data):
    title = config["output"]["file"]
    output_dir = os.path.dirname(title)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    np.save(title, data)

    logging.info(f"Saved random temperature fields to {title}")
    return data


def _generate_gaussian_batch(args):
    (
        data_vol,
        Elx,
        Elz,
        Elx_intp,
        Elz_intp,
        length_scale,
        anis,
        seed,
    ) = args

    if seed is not None:
        np.random.seed(seed)
    else:
        np.random.seed()

    return generate_gaussian(
        data_vol,
        Elx,
        Elz,
        Elx_intp,
        Elz_intp,
        length_scale,
        anis,
    )


def create_gaussian_temperature_fields(config):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

    seed = config.get("seed", None)
    if seed is not None:
        np.random.seed(seed)

    grid_cfg = config.get("grid", config)
    samples_cfg = config.get("samples", config)
    kernel_cfg = config.get("kernel", config)

    batch_size = samples_cfg["batch_size"]
    data_vol_list = np.round(
        np.logspace(
            samples_cfg["data_vol_logspace_start"],
            samples_cfg["data_vol_logspace_end"],
            batch_size,
        )
    )

    Elx = grid_cfg["Elx"]
    Elz = grid_cfg["Elz"]
    Elx_intp = grid_cfg.get("Elx_intp", Elx)
    Elz_intp = grid_cfg.get("Elz_intp", Elz)

    anis = kernel_cfg.get("anis", 0.5)

    length_scale_list = np.linspace(
        kernel_cfg["length_scale_start"],
        kernel_cfg["length_scale_end"],
        batch_size,
    )

    total_vol = int(np.sum(data_vol_list))

    data = np.zeros(((total_vol, Elz_intp + 1, Elx_intp + 1)))
    ini_index = 0

    num_processes = samples_cfg.get("num_processes", 1)
    if num_processes > 1:
        gaussian_args = []
        for i in range(batch_size):
            if seed is None:
                batch_seed = None
            else:
                batch_seed = int(seed) + i
            gaussian_args.append(
                (
                    int(data_vol_list[i]),
                    Elx,
                    Elz,
                    Elx_intp,
                    Elz_intp,
                    length_scale_list[i],
                    anis,
                    batch_seed,
                )
            )

        with mp.Pool(processes=min(num_processes, batch_size)) as pool:
            results = pool.map(_generate_gaussian_batch, gaussian_args)

        for i, result in enumerate(results):
            data_vol = int(data_vol_list[i])
            data[ini_index : ini_index + data_vol, :, :] = result
            ini_index = ini_index + data_vol
    else:
        for i in range(batch_size):
            length_scale = length_scale_list[i]
            data_vol = int(data_vol_list[i])
            logging.info(
                f"Generating batch {i + 1}/{batch_size}, "
                f"data_vol={data_vol}, "
                f"length_scale={length_scale:.6f}"
            )
            data[ini_index : ini_index + data_vol, :, :] = generate_gaussian(
                data_vol,
                Elx,
                Elz,
                Elx_intp,
                Elz_intp,
                length_scale,
                anis,
            )
            ini_index = ini_index + data_vol

    bc_cfg = config.get("boundary_conditions", {})
    if bc_cfg.get("forcing_side_wall_periodic_bc", False):
        data = _apply_side_wall_periodic_bc(data)

    return _save_random_temperature_fields(config, data)


def generate_exponential_subset(start_idx, end_idx, dim, var, len_scale, anis, Elz, Elx, seed):
    if gs is None:
        raise ImportError("gstools is required for field_type='exponential'.")

    Nz = Elz + 1
    Nx = Elx + 1

    model = gs.Exponential(dim=dim, var=var, len_scale=len_scale, anis=anis)
    z, x = range(Nz), range(Nx)
    srf = gs.SRF(model)
    try:
        srf.set_pos([z, x], "structed")
    except ValueError:
        srf.set_pos([z, x], "structured")

    subset_data = []
    for i in range(start_idx, end_idx):
        field = srf(seed=i + seed, store=f"field{i}")
        if field is None and hasattr(srf, "field"):
            field = srf.field
        if field is None:
            field = np.array(srf)
        subset_data.append(np.array(field))
        if i % 100 == 0:
            logging.info(f"Process {mp.current_process().name} - Step {i}")

    return np.array(subset_data)


def parallel_exponential_random(dim, var, len_scale, anis, Elz, Elx, seed, data_vol, num_processes):
    if data_vol < 1:
        raise ValueError("data_vol must be positive.")

    num_processes = max(1, min(num_processes, data_vol))
    chunk_size = data_vol // num_processes
    ranges = [(i * chunk_size, (i + 1) * chunk_size) for i in range(num_processes)]
    ranges[-1] = (ranges[-1][0], data_vol)

    args = [
        (start, end, dim, var, len_scale, anis, Elz, Elx, seed)
        for start, end in ranges
        if end > start
    ]

    with mp.Pool(processes=num_processes) as pool:
        results = pool.starmap(generate_exponential_subset, args)

    combined_data = np.concatenate(results, axis=0)

    data_min = combined_data.min(axis=(1, 2), keepdims=True)
    data_max = combined_data.max(axis=(1, 2), keepdims=True)
    scaled_array = (combined_data - data_min) / (data_max - data_min)

    return scaled_array


def create_exponential_temperature_fields(config):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

    grid_cfg = config.get("grid", config)
    samples_cfg = config.get("samples", config)
    kernel_cfg = config.get("kernel", config)

    dim = kernel_cfg.get("dim", 2)
    var = kernel_cfg.get("var", 1.0)
    len_scale = kernel_cfg["length_scale"]
    anis = kernel_cfg.get("anis", 0.5)

    Elx = grid_cfg["Elx"]
    Elz = grid_cfg["Elz"]
    Elx_intp = grid_cfg.get("Elx_intp", Elx)
    Elz_intp = grid_cfg.get("Elz_intp", Elz)

    seed = config.get("seed", 0)
    if seed is None:
        seed = 0
    data_vol = samples_cfg["data_vol"]
    num_processes = samples_cfg.get("num_processes", 1)

    logging.info(
        f"Generating exponential random fields, "
        f"data_vol={data_vol}, "
        f"len_scale={len_scale}, "
        f"num_processes={num_processes}"
    )

    data = parallel_exponential_random(
        dim,
        var,
        len_scale,
        anis,
        Elz,
        Elx,
        seed,
        data_vol,
        num_processes,
    )

    data = _interp_random_fields_linear(data, Elx, Elz, Elx_intp, Elz_intp)

    bc_cfg = config.get("boundary_conditions", {})
    if bc_cfg.get("forcing_top_bottom_dirichlet_bc", False):
        data = _apply_top_bottom_dirichlet_bc(data)
    if bc_cfg.get("forcing_side_wall_periodic_bc", False):
        data = _apply_side_wall_periodic_bc(data)

    return _save_random_temperature_fields(config, data)


def create_random_temperature_fields(config):
    field_type = config.get("field_type", "gaussian_dirichlet_bc")

    if field_type == "gaussian_dirichlet_bc":
        return create_gaussian_temperature_fields(config)
    if field_type == "exponential":
        return create_exponential_temperature_fields(config)

    raise ValueError(f"Unknown field_type: {field_type}")
