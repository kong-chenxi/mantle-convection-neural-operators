# Warnings and Repository Hygiene

Keep generated data and checkpoints out of the GitHub repository.

## Generated Data

`data/` should contain only small example files and compact sample outputs. If users generate full training datasets or long numerical runs in-place, they should update `.gitignore` before committing.

Possible future ignore rules for large local runs include:

```text
data/data_driven_training/
data/stokes_pino_training/
*.h5
*.npy
*.pth
*.pt
```

These rules are not enabled by default here because the repository currently keeps small sample files under `data/`.

## Checkpoints

Large model checkpoints should not be committed to GitHub. Use public data hosting, institutional storage, or a local path recorded in `model_registry.user.json`.

## Long Runs

Underworld simulations and inversion notebooks can run for a long time. For long jobs, write logs to an output-specific `logs/` directory and keep `.pid` files out of version control.
