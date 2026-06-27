# Training

The training scripts preserve the main data flow of the research code while exposing settings through JSON files.

## Data-Driven Operators

The forward, reverse, and variable-Rayleigh convection operators share one training implementation:

```bash
python scripts/data_driven_training.py configs/forward_training.json
python scripts/data_driven_training.py configs/reverse_training.json
python scripts/data_driven_training.py configs/variable_rayleigh_training.json
```

The JSON files define the input and output channels, data paths, model parameters, optimizer settings, checkpoint behavior, and output locations.

The three configurations correspond to:

- forward convection;
- reverse convection;
- variable Rayleigh number forward convection.

The training code uses memory-mapped NumPy loading through `np.load(..., mmap_mode="r")` for standard `.npy` datasets.

## Stokes PINO

The physics-informed Stokes neural operator is trained through:

```bash
python scripts/stokes_pino_training.py configs/stokes_pino_training.json
```

This workflow uses random temperature fields as inputs and a physics-informed residual loss for the Stokes system.

## Checkpoints

Training scripts can start from a checkpoint when the corresponding JSON has restart enabled.
