# Quick Start

The fastest way to explore the package is to load a registered neural operator and run a small example notebook.

## List Model Entries

```bash
python scripts/list_model_registry.py
```

The stable model types are:

```text
forward_convection_neural_operator
variable_rayleigh_forward_convection_neural_operator
reverse_convection_neural_operator
stokes_physics_informed_neural_operator
```

## Load a Model

```python
from neural_operators.models.loaders import model

forward_operator = model(
    type="forward_convection_neural_operator",
    device="cuda",
)
```

Model entries can use either local checkpoint paths or public `download_url` entries.

## Run Examples

Start with:

```text
examples/01_load_model_registry.ipynb
examples/02_forward_convection.ipynb
```

Then continue to:

```text
examples/03_stokes_PINO.ipynb
examples/04_reverse_convection.ipynb
examples/05_inverse_convection.ipynb
```
