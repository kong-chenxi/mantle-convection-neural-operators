# Model Registry

Pretrained neural-operator metadata is stored inside the package:

```text
src/neural_operators/configs/model_registry.json
src/neural_operators/configs/model_registry.user.json
```

`model_registry.json` is the default package registry. `model_registry.user.json` stores user overrides.

## Published Checkpoints

The pretrained checkpoints are hosted on [Caltech Data](https://data.caltech.edu/records/mx664-fpw98). Direct download links are listed below.

| Operator in the paper | Checkpoint download URL |
| --- | --- |
| $\mathbf{F}^{+1}_{\phi 5}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_ra1e5_1dt.pth?download=1> |
| $\mathbf{F}^{+2}_{\phi 5}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_ra1e5_2dt.pth?download=1> |
| $\mathbf{F}^{+4}_{\phi 5}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_ra1e5_4dt.pth?download=1> |
| $\mathbf{F}^{+1}_{\phi 6}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_ra1e6_1dt.pth?download=1> |
| $\mathbf{F}^{+2}_{\phi 6}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_ra1e6_2dt.pth?download=1> |
| $\mathbf{F}^{+4}_{\phi 6}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_ra1e6_4dt.pth?download=1> |
| $\mathbf{F}^{+1}_{\phi 7}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_ra1e7_1dt.pth?download=1> |
| $\mathbf{F}^{+2}_{\phi 7}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_ra1e7_2dt.pth?download=1> |
| $\mathbf{F}^{+4}_{\phi 7}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_ra1e7_4dt.pth?download=1> |
| $\mathbf{F}^{+1}_{\phi_\mathrm{Ra}}$ | <https://data.caltech.edu/records/mx664-fpw98/files/forward_varra_1dt.pth?download=1> |
| $\mathbf{F}^{-1}_{\phi 7}$ | <https://data.caltech.edu/records/mx664-fpw98/files/reverse_ra1e7_1dt.pth?download=1> |
| $\mathbf{F}^{-2}_{\phi 7}$ | <https://data.caltech.edu/records/mx664-fpw98/files/reverse_ra1e7_2dt.pth?download=1> |
| $\mathbf{F}^{-4}_{\phi 7}$ | <https://data.caltech.edu/records/mx664-fpw98/files/reverse_ra1e7_4dt.pth?download=1> |
| $\mathbf{S}_{\phi}$ | <https://data.caltech.edu/records/mx664-fpw98/files/stokes_pino.pth?download=1> |

## Load the Registry

```python
from neural_operators.models.registry import load_model_registry

registry = load_model_registry()
```

## Load a Model

```python
from neural_operators.models.loaders import model

forward_operator = model(
    type="forward_convection_neural_operator",
    device="cuda",
)
```

The returned object contains:

```python
forward_operator.type
forward_operator.entry
forward_operator.torch_model
```

To release GPU memory:

```python
forward_operator.delete()
```

## Temporary Overrides

Temporary overrides affect only the current model instance (either checkpoint or url):

```python
forward_operator = model(
    type="forward_convection_neural_operator",
    checkpoint="/path/to/checkpoint.pth",
    download_url="checkpoint.pth?download=1",
    device="cuda",
)
```

This does not modify either registry file.

## Persistent Registry Updates

Persistent user changes should be made through (both checkpoint and url can be edited):

```python
from neural_operators.models.registry import update_model_registry

update_model_registry(
    type="forward_convection_neural_operator",
    checkpoint="/path/to/checkpoint.pth",
    download_url="checkpoint.pth?download=1",
)
```

If the current registry is the package default, the update is written to `model_registry.user.json`.
