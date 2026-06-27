# Configuration Files

The JSON files in `configs/` provide small examples for running the main workflows. JSON does not allow inline comments, so this page explains the main fields. Paths in these files are examples and should be edited for the local machine or cluster. Most recommended values are already used in the provided JSON files, but some parameters have been changed to keep the demos lightweight. Recommended values for full training runs are listed below where they differ from the demo settings.

## Random Temperature Fields

Files:

```text
configs/create_random_temperature_fields_gaussian_dirichlet_bc_kernel.json
configs/create_random_temperature_fields_exponential_kernel.json
```

| Field | Meaning | Recommended Values |
| --- | --- | --- |
| `field_type` | Random-field generator to use: `gaussian_dirichlet_bc` or `exponential`. |  |
| `seed` | Random seed. Use `null` for non-deterministic sampling. |  |
| `grid.Elx`, `grid.Elz` | Coarse grid element counts in x and z. Arrays have shape `(Elz + 1, Elx + 1)`. |  |
| `grid.Elx_intp`, `grid.Elz_intp` | Interpolated output grid element counts. |  |
| `samples.data_vol` | Number of exponential random fields to generate. |  |
| `samples.batch_size` | Number of Gaussian batches with different length scales and data volumes. | 3 (to generate enough training data) |
| `samples.data_vol_logspace_start`, `samples.data_vol_logspace_end` | Log10 range used to set the Gaussian batch sizes. |  |
| `samples.num_processes` | Number of worker processes for field generation. |  |
| `kernel.dim` | Dimension passed to the exponential covariance model. |  |
| `kernel.var` | Variance passed to the exponential covariance model. |  |
| `kernel.anis` | Horizontal/vertical anisotropy factor in the covariance model. |  |
| `kernel.length_scale` | Exponential-kernel correlation length. |  |
| `kernel.length_scale_start`, `kernel.length_scale_end` | Gaussian-kernel correlation-length range across batches. | 4,4 (to generate enough training data) |
| `boundary_conditions.forcing_top_bottom_dirichlet_bc` | Set bottom temperature to 1 and top temperature to 0. This option is only used by the exponential-kernel generator. |  |
| `boundary_conditions.forcing_side_wall_periodic_bc` | Copy the right boundary to the left boundary. |  |
| `output.file` | Output `.npy` file name. |  |

## npy2h5

File:

```text
configs/npy2h5.json
```

| Field | Meaning | Recommended Values |
| --- | --- | --- |
| `input.file` | Input `.npy` temperature array, either 2-D or 3-D `(sample, z, x)`. |  |
| `output.dir` | Directory where Underworld-readable `.h5` files are written. |  |
| `output.init_temp_name` | Optional base name used in `file_name_pattern`; defaults to the input file stem. |  |
| `output.file_name_pattern` | Output filename template. Available fields include `{init_temp_name}`, `{sample_index}`, `{local_index}`, and `{input_stem}`. |  |
| `mesh.boxLength`, `mesh.boxHeight` | Physical domain size used for the Underworld mesh. |  |
| `mesh.Elx`, `mesh.Elz` | Mesh element counts. If omitted, inferred from the input array shape. |  |
| `mesh.periodic_x` | Whether the Underworld mesh is periodic in x. |  |
| `data.start_index` | First input sample to convert. |  |
| `data.count` | Number of samples to convert. |  |
| `data.reverse_vertical` | Reverse the vertical index before saving to `.h5`. |  |
| `data.forcing_side_wall_periodic_bc` | Copy the right boundary to the left boundary before saving. |  |

## Numerical Convection

Files:

```text
configs/forward_convection.json
configs/negative_buoyancy_convection.json
```

| Field | Meaning | Recommended Values |
| --- | --- | --- |
| `run.run_note` | Descriptive run label. Can be interpolated into `output.location`. |  |
| `run.data_vol` | Number of temperature initial conditions to integrate. |  |
| `run.no_begin` | Starting sample index. |  |
| `input.h5_dir` | Directory containing initial-temperature `.h5` files. |  |
| `input.init_temp_name` | Base name for initial-temperature files. |  |
| `input.file_pattern` | Filename template for each initial condition. |  |
| `output.location` | Root directory for generated Underworld output. |  |
| `output.save_temp` | Prefix for saved temperature `.h5` files. |  |
| `output.save_velo_x`, `output.save_velo_z` | Prefixes for saved velocity-component `.h5` files. |  |
| `output.save_ra` | Prefix for saved Rayleigh-number `.npy` files. |  |
| `output.save_state_flag` | Prefix for saved output-state flag arrays. |  |
| `output.save_state_temp` | Prefix for saved restart-state temperature files. |  |
| `mesh.boxLength`, `mesh.boxHeight` | Model-domain dimensions. |  |
| `mesh.Elx`, `mesh.Elz` | Underworld mesh element counts. |  |
| `mesh.periodic_x` | Whether the x direction is periodic. |  |
| `time.auto_dt` | If true, use only the CFL time step and storage interval limit; otherwise also limit by `1/Ra`. |  |
| `time.steps_to_solve` | Maximum number of time steps. | 50000 (to create enough training data at Ra = 1e7) |
| `time.maximum_dimless_time` | Total dimensionless time represented by the stored sequence. | 0.001 (to create enough training data at Ra = 1e7) |
| `time.dp_to_store` | Number of stored output states. | 200 (to create enough training data at Ra = 1e7) |
| `time.output_gap` | Initial allocation control for output storage; stored states are still selected by dimensionless time. |  |
| `physics.seed` | Random seed for Rayleigh-number sampling. |  |
| `physics.ra_min`, `physics.ra_max` | Log10 Rayleigh-number range. Equal values produce a fixed Rayleigh number. |  |
| `physics.ra_random_scale` | Random perturbation scale within the Rayleigh-number range. |  |
| `physics.visc0`, `physics.visc_min`, `physics.visc_max` | Constant viscosity value and clipping bounds. |  |
| `physics.heat_flux` | Source term for temperature advection-diffusion. |  |
| `physics.temp_min`, `physics.temp_max` | Temperature range used in the numerical setup. |  |
| `physics.bottom_temperature`, `physics.top_temperature` | Dirichlet temperatures at bottom and top boundaries. |  |
| `physics.advection_velocity_sign` | `1.0` for forward advection; `-1.0` for negative-buoyancy/reverse-style integration. |  |
| `continue_run.enabled` | Load from a previously saved state instead of the original initial conditions. |  |
| `continue_run.mark` | Suffix used when writing continued-run state files. |  |
| `continue_run.previous_enabled` | Read a previously marked continued state. |  |
| `continue_run.previous_mark` | Suffix of the previous continued state to read. |  |

## h52train

File:

```text
configs/h52train.json
```

| Field | Meaning | Recommended Values |
| --- | --- | --- |
| `input.uw_output_location` | Root directory containing Underworld `h5file/` and `npyfile/` outputs. |  |
| `input.h5_dir`, `input.npy_dir` | Subdirectories containing `.h5` field files and `.npy` auxiliary files. |  |
| `input.start_no` | First numerical run index to read. |  |
| `input.data_vol` | Number of numerical runs to read. |  |
| `input.temperature_name` | Prefix of saved temperature `.h5` files. |  |
| `input.velocity_x_name`, `input.velocity_z_name` | Prefixes of saved velocity-component `.h5` files. |  |
| `input.ra_name` | Prefix of saved Rayleigh-number `.npy` files. |  |
| `input.state_flag_name` | Prefix of saved state-flag `.npy` files. |  |
| `grid.Elx`, `grid.Elz` | Underworld mesh element counts. The reader uses `(Elz + 1, Elx + 1)` nodes. |  |
| `grid.output_num` | Maximum number of stored states to read from each `.h5` file. |  |
| `pairing.gap` | Time-index separation used to form a training pair. Input temperature is taken from `ts - gap`, output temperature from `ts`. | The provided example `train_gap*_*.npy` arrays are empty placeholders because the included convection sequence is too short for `gap=5`. Generate a longer convection sequence with the numerical convection scripts before using `h52train` for real training data. |
| `pairing.flag_check` | State-flag rule: `current` checks `flip_flag[ts]`, `window` checks all flags from `ts-gap+1` through `ts`, and `none` disables the check. |  |
| `output.training_data_dir` | Directory where `train_gap*_*.npy` arrays are written. |  |

## Data-Driven Training

Files:

```text
configs/forward_training.json
configs/reverse_training.json
configs/variable_rayleigh_training.json
```

| Field | Meaning | Recommended Values |
| --- | --- | --- |
| `run_name` | Base name for checkpoint and loss files. |  |
| `seed` | NumPy and PyTorch random seed. |  |
| `device.cuda_no` | CUDA device index; CPU is used automatically if CUDA is unavailable. |  |
| `data.train_data_loc`, `data.eval_data_loc` | Directories containing training and evaluation `.npy` arrays. | For `variable_rayleigh_training.json`, generate `data/data_driven_training/variable_ra/training_dataset/` before running; this lightweight repository does not include the full variable-Rayleigh training arrays. |
| `data.train_size`, `data.eval_size` | Number of training and evaluation samples. |  |
| `data.split.type` | `sequential` uses the first `eval_size + train_size` samples; `random` samples a permutation. |  |
| `data.split.seed` | Seed for random split selection. |  |
| `data.channels.input` | Ordered input channels. One channel becomes one model input feature. |  |
| `data.channels.output` | Ordered output channels. One channel becomes one model output feature. |  |
| `channel.name` | Human-readable channel name. |  |
| `channel.file` | `.npy` file to read for this channel. |  |
| `channel.subtract` | Optional `.npy` file to subtract sample-wise, used for temperature increments. |  |
| `channel.transform` | Optional transform; currently `log10` is supported. |  |
| `channel.scale` | Optional multiplicative scale. |  |
| `channel.divide_by` | Optional scalar or `.npy` file used for division. |  |
| `channel.broadcast_to_grid` | Broadcast scalar sample data, such as log10(Ra), to the full spatial grid. |  |
| `model.modes` | Number of Fourier modes in each spatial direction. |  |
| `model.hidden_channels` | Width of the TFNO latent representation. |  |
| `model.n_layers` | Number of TFNO layers. |  |
| `model.lifting_channel_ratio`, `model.projection_channel_ratio` | NeuralOperator lifting/projection width ratios. |  |
| `model.rank` | Tensor factorization rank used by TFNO. |  |
| `model.grid_boundaries` | Coordinate boundaries passed to `GridEmbedding2D`. |  |
| `model.in_channels`, `model.out_channels` | Expected numbers of input and output channels. |  |
| `model.restart` | Load an existing checkpoint before training. |  |
| `model.checkpoint` | Checkpoint path used when `restart` is true. |  |
| `training.epoch_number` | Number of training epochs. |  |
| `training.batch_size` | Batch size for training and evaluation. |  |
| `training.learning_rate` | Adam learning rate. |  |
| `training.weight_decay` | Adam weight decay. |  |
| `training.scheduler_milestones` | Epochs where the learning rate is multiplied by `scheduler_gamma`. |  |
| `training.scheduler_gamma` | MultiStepLR decay factor. |  |
| `training.num_workers` | PyTorch DataLoader worker count. |  |
| `training.pin_memory` | DataLoader pinned-memory flag. |  |
| `training.eval_metrics` | Evaluation metrics to save, currently `h1` and/or `l2`. |  |
| `output.model_loc` | Directory for checkpoints and loss files. |  |
| `output.save_every_epoch` | Save checkpoint and losses after each epoch. |  |
| `output.eval_loss_name` | Base name for saved evaluation-loss files. |  |

## Stokes PINO Training

File:

```text
configs/stokes_pino_training.json
```

| Field | Meaning | Recommended Values |
| --- | --- | --- |
| `run_name`, `seed`, `device.cuda_no` | Same role as in data-driven training. |  |
| `grid.Nx`, `grid.Ny` | Number of grid nodes for Stokes PINO training. |  |
| `grid.Lx`, `grid.Ly` | Physical domain size used by the Stokes residual loss. |  |
| `physics.Ra` | Rayleigh number in the Stokes equations. |  |
| `physics.eta` | Viscosity used in the Stokes residual. |  |
| `physics.periodic` | Whether periodic boundary residuals are included. |  |
| `physics.loss_weights.continuity` | Weight for incompressibility residual. |  |
| `physics.loss_weights.momentum_x`, `physics.loss_weights.momentum_y` | Weights for x and y momentum residuals. |  |
| `physics.loss_weights.free_slip` | Weight for free-slip boundary residual. |  |
| `physics.loss_weights.normal` | Weight for pressure-normalization residual. |  |
| `physics.loss_weights.periodic` | Weight for periodic boundary residual. |  |
| `data.train_data_loc` | Directory containing random temperature input arrays. |  |
| `data.input_temp_file` | `.npy` file of random temperature fields. |  |
| `data.physics_training_data_size` | Number of physics-training samples. | 10000 |
| `data.evaluation_data_size` | Number of evaluation samples. | 100 |
| `data.evaluation_offset` | Starting index for evaluation samples. |  |
| `data.shuffle_input_array` | Shuffle the temperature array before selecting samples. |  |
| `model.*` | Same TFNO fields as in data-driven training. |  |
| `training.epoch_number`, `training.batch_size`, `training.learning_rate`, `training.weight_decay` | Same role as in data-driven training. |  |
| `training.eval_batch_size` | Evaluation batch size. |  |
| `training.scheduler_milestones`, `training.scheduler_gamma` | MultiStepLR schedule. |  |
| `training.num_workers`, `training.pin_memory` | DataLoader options. |  |
| `output.model_loc` | Directory for checkpoint and loss files. |  |
| `output.save_every_epoch` | Included for consistency; the Stokes trainer saves at every epoch. |  |

## Forward Integration

File:

```text
configs/forward_integration.json
```

| Field | Meaning | Recommended Values |
| --- | --- | --- |
| `type` | Model type name from the model registry. |  |
| `device` | Requested device, for example `cpu` or `cuda:0`; falls back to CPU if CUDA is unavailable. |  |
| `require_checkpoint` | If true, fail when no checkpoint or download URL is configured. |  |
| `model_registry` | Optional registry JSON path. If omitted, the package default registry is used. |  |
| `input.temperature_file` | Input `.npy` temperature array. |  |
| `input.sample_index` | Sample index to use when `temperature_file` is a 3-D array. |  |
| `input.rayleigh_number` | Rayleigh number passed to variable-Rayleigh integration logic. |  |
| `integration.n_steps` | Number of autoregressive model steps. |  |
| `integration.enforce_boundary_conditions` | Reapply thermal boundary conditions during integration. |  |
| `integration.save_velocity` | Save velocity outputs in the `.npz` result when the model predicts them. |  |
| `output.file` | Output `.npz` file. |  |
