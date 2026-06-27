# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: numerical reproducibility (`docs/numerical.yml`).

import logging
import os
import time

import numpy as np
import underworld as uw
from underworld import function as fn


def _resolve_path(path, base_dir):
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir, path)


def _format_file_name(pattern, init_temp_name, sample_index):
    return pattern.format(
        init_temp_name=init_temp_name,
        sample_index=sample_index,
        no=sample_index,
    )


def _get_input_temperature_file(config, output_location, no):
    input_cfg = config["input"]
    continue_cfg = config.get("continue_run", {})

    save_state_file1 = config.get("output", {}).get("save_state_temp", "state_temp")

    if continue_cfg.get("enabled", False):
        if continue_cfg.get("previous_enabled", False):
            file_name = save_state_file1 + "_" + continue_cfg.get("previous_mark", "c0") + "_no" + str(no) + ".h5"
            return os.path.join(output_location, "h5file", file_name)
        file_name = save_state_file1 + "_no" + str(no) + ".h5"
        return os.path.join(output_location, "h5file", file_name)

    h5_dir = input_cfg["h5_dir"]
    init_temp_name = input_cfg["init_temp_name"]
    file_pattern = input_cfg.get("file_pattern", "{init_temp_name}_no{sample_index}.h5")
    file_name = _format_file_name(file_pattern, init_temp_name, no)
    return os.path.join(h5_dir, file_name)


def _save_h5(output_location, label, no, field, continue_run=False, continue_mark=""):
    if continue_run:
        title = os.path.join(output_location, "h5file", label + "_" + continue_mark + "_no" + str(no) + ".h5")
    else:
        title = os.path.join(output_location, "h5file", label + "_no" + str(no) + ".h5")
    field.save(title)


def _save_npy(output_location, label, no, data, continue_run=False, continue_mark=""):
    if continue_run:
        title = os.path.join(output_location, "npyfile", label + "_" + continue_mark + "_no" + str(no) + ".npy")
    else:
        title = os.path.join(output_location, "npyfile", label + "_no" + str(no) + ".npy")
    np.save(title, data)


def run_underworld_convection(config):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s\tCurrent_Step:%(cs)s\tCurrent_time:%(ct)s\tTime1:%(t1)s\tDt:%(dt)s\tTimetostore:%(st)s\n",
        style="%",
    )

    base_dir = config.get("_repo_root", os.getcwd())

    run_cfg = config.get("run", {})
    mesh_cfg = config.get("mesh", {})
    time_cfg = config.get("time", {})
    physics_cfg = config.get("physics", {})
    output_cfg = config.get("output", {})
    continue_cfg = config.get("continue_run", {})

    run_note = run_cfg.get("run_note", "")
    data_vol = run_cfg.get("data_vol", 1)
    no_begin = run_cfg.get("no_begin", 0)
    N = data_vol

    output_location = _resolve_path(output_cfg["location"].format(run_note=run_note), base_dir)
    os.makedirs(os.path.join(output_location, "h5file"), exist_ok=True)
    os.makedirs(os.path.join(output_location, "npyfile"), exist_ok=True)

    input_cfg = config["input"]
    input_cfg["h5_dir"] = _resolve_path(input_cfg["h5_dir"], base_dir)

    boxHeight = mesh_cfg.get("boxHeight", 1.0)
    boxLength = mesh_cfg.get("boxLength", 2.0)
    Elx = mesh_cfg.get("Elx", 256)
    Elz = mesh_cfg.get("Elz", 256)
    Nx = Elx + 1
    Nz = Elz + 1
    periodic_x = mesh_cfg.get("periodic_x", True)

    auto_dt = time_cfg.get("auto_dt", False)
    steps_to_solve = time_cfg.get("steps_to_solve", 50000)
    maximum_dimless_time = time_cfg.get("maximum_dimless_time", 0.001)
    dp_to_store = time_cfg.get("dp_to_store", 200)
    output_num = max(steps_to_solve // max(time_cfg.get("output_gap", 4), 1), dp_to_store)

    save_feature_file4 = output_cfg.get("save_ra", "fea_ra")
    save_label_file1 = output_cfg.get("save_temp", "lab_temp")
    save_label_file3 = output_cfg.get("save_velo_x", "lab_velo1")
    save_label_file9 = output_cfg.get("save_velo_z", "lab_velo2")
    save_aux_file1 = output_cfg.get("save_state_flag", "output_state_flag")

    visc0 = physics_cfg.get("visc0", 1.0)
    visc_max = physics_cfg.get("visc_max", 1000000.0)
    visc_min = physics_cfg.get("visc_min", 1.0)
    ra_min = physics_cfg.get("ra_min", 7.0)
    ra_max = physics_cfg.get("ra_max", ra_min)
    ra_random_scale = physics_cfg.get("ra_random_scale", 0.16)
    heat_flux = physics_cfg.get("heat_flux", 0.0)
    tempMin = physics_cfg.get("temp_min", 0.0)
    tempMax = physics_cfg.get("temp_max", 1.0)
    bottom_temperature = physics_cfg.get("bottom_temperature", 1.0)
    top_temperature = physics_cfg.get("top_temperature", 0.0)
    advection_velocity_sign = physics_cfg.get("advection_velocity_sign", 1.0)

    seed = physics_cfg.get("seed", None)
    if seed is not None:
        np.random.seed(seed + no_begin)

    time_cpu = np.zeros((data_vol, steps_to_solve))

    mesh = uw.mesh.FeMesh_Cartesian(
        elementType=("Q1/dQ0"),
        elementRes=(Elx, Elz),
        minCoord=(0.0, 0.0),
        maxCoord=(boxLength, boxHeight),
        periodic=[periodic_x, False],
    )

    velocityField = mesh.add_variable(nodeDofCount=2)
    pressureField = mesh.subMesh.add_variable(nodeDofCount=1)
    temperatureField = mesh.add_variable(nodeDofCount=1)
    temperatureDotField = mesh.add_variable(nodeDofCount=1)
    velo1rec_Field = mesh.add_variable(nodeDofCount=dp_to_store)
    velo2rec_Field = mesh.add_variable(nodeDofCount=dp_to_store)
    temprec_Field = mesh.add_variable(nodeDofCount=dp_to_store)

    velocityField.data[:] = [0.0, 0.0]
    pressureField.data[:] = 0.0
    temperatureDotField.data[:] = 0.0

    ra_list = np.zeros(N)
    ra_list = (ra_min + ra_max) / 2.0 + (ra_max - ra_min) * np.random.randn(N, 1) * ra_random_scale
    time_embs = np.zeros((output_num, data_vol))

    viscosityField = mesh.add_variable(1)
    viscosity = fn.misc.max(fn.misc.min(visc0, visc_max), visc_min)

    bottomWall = mesh.specialSets["MinJ_VertexSet"]
    topWall = mesh.specialSets["MaxJ_VertexSet"]
    leftWall = mesh.specialSets["MinI_VertexSet"]
    rightWall = mesh.specialSets["MaxI_VertexSet"]
    emptyWall = mesh.specialSets["Empty"]
    botSet = mesh.specialSets["Bottom_VertexSet"]
    topSet = mesh.specialSets["Top_VertexSet"]
    jWalls = bottomWall + topWall

    velBC = uw.conditions.DirichletCondition(
        variable=velocityField,
        indexSetsPerDof=(emptyWall, jWalls),
    )
    tempBC = uw.conditions.DirichletCondition(temperatureField, jWalls)

    for no_count in range(data_vol):
        no = no_begin + no_count
        velocityField.data[:] = [0.0, 0.0]
        pressureField.data[:] = 0.0
        temperatureDotField.data[:] = 0.0

        Ra = np.squeeze(10.0**ra_list[no_count])

        densityFn = Ra * temperatureField
        z_hat = (0.0, 1.0)
        buoyancyFn = densityFn * z_hat
        deltaTemp = tempMax - tempMin

        title = _get_input_temperature_file(config, output_location, no)
        temperatureField.load(title)

        for index, coord in enumerate(mesh.data):
            if coord[1] < boxHeight / Elz:
                temperatureField.data[index] = bottom_temperature

        temperatureField.data[botSet] = bottom_temperature
        temperatureField.data[topSet] = top_temperature

        stokes = uw.systems.Stokes(
            velocityField=velocityField,
            pressureField=pressureField,
            conditions=velBC,
            fn_viscosity=viscosity,
            fn_bodyforce=buoyancyFn,
        )

        solver = uw.systems.Solver(stokes)
        solver.set_inner_method("mg")

        if advection_velocity_sign < 0:
            adv_velocity = -velocityField
        else:
            adv_velocity = velocityField

        advDiff = uw.systems.AdvectionDiffusion(
            phiField=temperatureField,
            phiDotField=temperatureDotField,
            velocityField=adv_velocity,
            fn_diffusivity=1.0,
            fn_sourceTerm=heat_flux,
            conditions=tempBC,
        )

        def update():
            if auto_dt == 0 or auto_dt is False:
                dt = min(1.0 / Ra, advDiff.get_max_dt(), maximum_dimless_time / dp_to_store)
            else:
                dt = min(advDiff.get_max_dt(), maximum_dimless_time / dp_to_store)
            advDiff.integrate(dt)

            return time1 + dt, step + 1, dt

        time1 = 0.0
        step = 0
        steps_end = steps_to_solve

        time_rec = np.zeros(steps_end)
        timestep_rec = np.zeros(steps_end)
        output_state_flag = np.zeros(dp_to_store)

        dt = 0
        output_count = 0
        next_dimless_time2store = (output_count + 1) * (maximum_dimless_time / dp_to_store)
        next_dimless_time2store = (output_count + 1) * (maximum_dimless_time / dp_to_store)

        while step < steps_end:
            solver.solve()
            time_cpu[no_count, int(step)] = time.time()

            old_time = time1
            time_rec[step] = time1

            next_dimless_time2store = output_count * (maximum_dimless_time / dp_to_store)
            need_to_output = step == 0 or (
                time1 >= next_dimless_time2store and time1 - dt <= next_dimless_time2store
            )

            if output_count >= dp_to_store:
                break
            elif output_count == 0:
                last_output_state = 0
                current_output_state = 0
                previous_dis_conti_signal = True

            time1, step, dt = update()

            dis_conti_signal = False
            signal = False

            previous_dis_conti_signal = previous_dis_conti_signal or dis_conti_signal

            timestep_rec[step - 1] = time1 - old_time

            if need_to_output:
                if previous_dis_conti_signal:
                    current_output_state = 0
                else:
                    current_output_state = 1

                output_state_flag[output_count] = current_output_state
                temprec_Field.data[:, output_count] = temperatureField.data[:, 0]
                velo1rec_Field.data[:, output_count] = velocityField.data[:, 0]
                velo2rec_Field.data[:, output_count] = velocityField.data[:, 1]

                time_embs[int(output_count), no_count] = time1
                output_count = output_count + 1

                previous_dis_conti_signal = False

        continue_run = continue_cfg.get("enabled", False)
        continue_run_mark = continue_cfg.get("mark", "c0")

        _save_h5(output_location, save_label_file1, no, temprec_Field, continue_run, continue_run_mark)
        _save_h5(output_location, save_label_file3, no, velo1rec_Field, continue_run, continue_run_mark)
        _save_h5(output_location, save_label_file9, no, velo2rec_Field, continue_run, continue_run_mark)
        _save_npy(output_location, save_feature_file4, no, np.array([Ra]), continue_run, continue_run_mark)
        _save_npy(output_location, save_aux_file1, no, output_state_flag, continue_run, continue_run_mark)

        logging.info(
            f"Saved Underworld outputs for no{no}",
            extra={"cs": step, "ct": output_count, "t1": time1, "dt": dt, "st": next_dimless_time2store},
        )

    return output_location
