# Workflows

Configuration fields for the JSON files are summarized in [configuration.md](configuration.md).
Run the commands below from the repository root so that relative paths in `configs/` resolve correctly.

## 1. Create Random Temperature Fields

```bash
python scripts/create_random_temperature_fields.py configs/create_random_temperature_fields_gaussian_dirichlet_bc_kernel.json
python scripts/create_random_temperature_fields.py configs/create_random_temperature_fields_exponential_kernel.json
```

Gaussian Dirichlet-boundary fields provide initial temperatures for numerical convection. Exponential fields provide random inputs for Stokes PINO training.

## 2. Convert Temperature Arrays to Underworld h5 Files

```bash
python scripts/npy2h5.py configs/npy2h5.json
```

This converts `.npy` temperature fields into `.h5` files that can be read by the Underworld numerical scripts.

## 3. Run Numerical Convection

```bash
python scripts/numerical_convection.py configs/forward_convection.json
python scripts/numerical_convection.py configs/negative_buoyancy_convection.json
```

The first command generates forward-convection data; the second runs the negative-buoyancy comparison used in inverse-convection tests.

## 4. Convert Underworld Outputs to Training Arrays

```bash
python scripts/h52train.py configs/h52train.json
```

This step converts Underworld `.h5` outputs into `.npy` arrays used by the neural-operator training scripts.

The `pairing.gap` parameter controls the time separation used to form each training pair. For a valid output index `ts`, `h52train` uses the temperature field at `ts - gap` as the input and the temperature field at `ts` as the output. The velocity fields are saved at the input time `ts - gap`, and the generated files are named with the same gap value, for example `train_gap5_input_temp.npy` and `train_gap5_output_temp.npy`.

## 5. Train Neural Operators

```bash
python scripts/data_driven_training.py configs/forward_training.json
python scripts/data_driven_training.py configs/reverse_training.json
python scripts/data_driven_training.py configs/variable_rayleigh_training.json
python scripts/stokes_pino_training.py configs/stokes_pino_training.json
```

Forward, reverse, and variable-Rayleigh models use the same trainer; their JSON files define the channels and model settings. The Stokes PINO uses a separate physics-informed training script.

## 6. Run Applications

Application demos live in `examples/`:

```text
02_forward_convection.ipynb
03_stokes_PINO.ipynb
04_reverse_convection.ipynb
05_inverse_convection.ipynb
```
