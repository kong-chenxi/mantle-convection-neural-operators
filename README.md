# Forward and Inverse Mantle Convection with Neural Operators

Code, examples, and reproducibility scripts for the paper:

**Forward and Inverse Mantle Convection with Neural Operators**  
Chenxi Kong, Michael Gurnis, and Zachary E. Ross  
Accepted in *Geophysical Journal International*

This repository contains the Python code used for forward and inverse mantle-convection experiments with neural operators. It covers 2-D thermal convection, Fourier neural operators, Stokes physics-informed neural operators, numerical data generation, and automatic-differentiation-based thermal state reconstruction.

## Overview

<p align="center">
  <img src="docs/assets/forward.gif" width="95%">
</p>

<p align="center">
  <img src="docs/assets/stokes_pino.gif" width="95%">
</p>

<p align="center">
  <img src="docs/assets/inverse.gif" width="95%">
</p>

## What This Repository Contains

The paper uses four neural-operator components:

| Component | Purpose |
| --- | --- |
| Forward convection neural operator $\mathbf{F}^{+n\Delta t}_{\phi}$ | Autoregressive forward thermal convection integrator. |
| Variable Rayleigh number forward convection neural operator $\mathbf{F}^{+n\Delta t}_{\phi_\text{Ra}}$ | Autoregressive forward convection integrator with Rayleigh number supplied as an input channel. |
| Reverse convection neural operator $\mathbf{F}^{-n\Delta t}_{\phi}$ | Autoregressive backward convection integrator of finite-time. |
| Stokes physics-informed neural operator $\mathbf{S}_{\phi}$ | Physics-informed surrogate for the Stokes (flow) operator: solving velocity and pressure fields from temperature. |

The repository also includes:

- training and data-generation tools for random temperature fields, Underworld-readable `.h5` files, numerical convection runs, training arrays, and surrogate models;
- application tools for loading pretrained checkpoints and running forward, reverse, Stokes PINO, and inverse convection workflows in notebooks.

Large training datasets and pretrained checkpoints are expected to be hosted outside GitHub. Small example arrays are included under `data/`.

## Repository Layout

```text
configs/        Example JSON files for data generation, training, numerical runs, and integration.
docs/           Detailed installation, workflow, data-format, and model-registry notes.
examples/       Notebook demos for loading models and running neural-operator applications.
scripts/        Thin command-line wrappers around the package functions.
src/            Python source code.
data/examples/  Small arrays used by the example notebooks.
```

## Installation

Clone the repository and install the package in editable mode:

```bash
git clone https://github.com/kong-chenxi/mantle-convection-neural-operators.git
cd mantle-convection-neural-operators
python -m pip install -e .
```

The neural-operator examples and the Underworld numerical workflows use different dependency stacks. The recommended environment files are:

- `docs/neural_operator.yml` for neural-operator inference, training, and notebooks;
- `docs/numerical.yml` for Underworld-based numerical reproducibility workflows.

See [docs/installation.md](docs/installation.md) for details.

## Quick Start

List available model entries:

```bash
python scripts/list_model_registry.py
```

Load a neural operator from the package registry:

```python
from neural_operators.models.loaders import model

forward_operator = model(
    type="forward_convection_neural_operator",
    device="cuda",
)
```

Run a short forward integration:

```python
import numpy as np
import torch

from neural_operators.applications.forward_integration import integrate_forward_operator

temperature = np.load("data/examples/convection_temperature_snapshot_02.npy")

with torch.no_grad():
    result = integrate_forward_operator(
        forward_operator.torch_model,
        temperature,
        forward_operator.entry,
        n_steps=20,
        rayleigh_number=1.0e7,
        enforce_bc=True,
        clamp_temperature=True,
    )
```

Start with the notebooks in `examples/`:

- [01_load_model_registry.ipynb](examples/01_load_model_registry.ipynb)
- [02_forward_convection.ipynb](examples/02_forward_convection.ipynb)
- [03_stokes_PINO.ipynb](examples/03_stokes_PINO.ipynb)
- [04_reverse_convection.ipynb](examples/04_reverse_convection.ipynb)
- [05_inverse_convection.ipynb](examples/05_inverse_convection.ipynb)

## Main Workflows

The paper workflow is:

```text
random temperature fields
-> npy2h5
-> Underworld convection integration
-> h52train
-> neural-operator training
-> forward / reverse / Stokes PINO / inverse convection applications
```

Each step has a script and a JSON configuration file. The scripts in `scripts/` read JSON files from `configs/`, so experiments can be reproduced or modified without rewriting the core Python functions.

More detailed notes are in:

- [docs/workflows.md](docs/workflows.md)
- [docs/configuration.md](docs/configuration.md)
- [docs/data_format.md](docs/data_format.md)
- [docs/training.md](docs/training.md)
- [docs/numerical_convection.md](docs/numerical_convection.md)

## Model Registry

Pretrained model metadata lives in:

```text
src/neural_operators/configs/model_registry.json
src/neural_operators/configs/model_registry.user.json
```

The four stable model types are:

- `forward_convection_neural_operator`
- `variable_rayleigh_forward_convection_neural_operator`
- `reverse_convection_neural_operator`
- `stokes_physics_informed_neural_operator`

## Data and Checkpoints

GitHub is used for code, small examples, and metadata. Full training data should be generated with the scripts provided, and model checkpoints should be downloaded separately from [Caltech Data](https://data.caltech.edu/records/mx664-fpw98). Direct checkpoint links are listed in [docs/model_registry.md](docs/model_registry.md).

## Citation

If you use this repository, please cite:

> Kong, C., Gurnis, M., and Ross, Z. E. (2026). Forward and Inverse Mantle Convection with Neural Operators. *Geophysical Journal International*. Accepted.

A citation file is provided in [CITATION.cff](CITATION.cff). The DOI will be updated when the paper is published.

## License

This repository is released under the MIT License. See [LICENSE](LICENSE).
