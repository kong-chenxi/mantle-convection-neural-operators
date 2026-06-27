# Numerical Convection

The numerical workflows are used to generate training data and comparison results with Underworld.

## Forward Convection

```bash
python scripts/numerical_convection.py configs/forward_convection.json
```

This reads initial temperature `.h5` files and integrates forward convection. The outputs include temperature, velocity components, Rayleigh number records, and completion flags.

## Negative-Buoyancy Convection

```bash
python scripts/numerical_convection.py configs/negative_buoyancy_convection.json
```

This workflow is used as a comparison method for inverse mantle convection.

## Batch-Style Runs

The JSON files can split a larger run into smaller batches by changing the sample range fields. This matches the original cluster workflow, where long runs were split across jobs.

## Logs

For long-running jobs, logs should be written under the relevant output directory, for example:

```text
data/data_driven_training/ra_1e7/uw_outputs/logs/
```

## Environment

These scripts require an environment with Underworld installed. `docs/numerical.yml` provides the Underworld reproducibility environment.
