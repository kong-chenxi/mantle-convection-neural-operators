# Data Format

This page records the array conventions used by the scripts and notebooks.

## Temperature Fields

Temperature snapshots are stored as 2-D arrays:

```text
(Nz, Nx)
```

Temperature sequences are stored as:

```text
(time, Nz, Nx)
```

The code follows the convention used in the paper workflows:

- top row: hot boundary value `1.0` where the original workflow requires it;
- bottom row: cold boundary value `0.0` where the original workflow requires it;
- side walls are periodic when enforced by the relevant workflow.

Some numerical conversion steps may map between NumPy array indexing and Underworld mesh storage. The conversion scripts preserve the convention expected by the downstream Underworld scripts.

## Neural-Operator Training Arrays

Data-driven training arrays are stored as `.npy` files. Typical fields include:

```text
train_gap*_input_temp.npy
train_gap*_output_temp.npy
train_gap*_output_velo1.npy
train_gap*_output_velo2.npy
train_gap*_input_ra.npy
```

The exact channel construction is controlled by the JSON files in `configs/`.

## Underworld Output Files

Numerical convection outputs are organized around:

```text
lab_temp_no{sample_index}.h5
lab_velo1_no{sample_index}.h5
lab_velo2_no{sample_index}.h5
fea_ra_no{sample_index}.npy
output_state_flag_no{sample_index}.npy
```

The Rayleigh number record is saved with the same sample index as the corresponding numerical case.

## Example Data

Small demo arrays are stored in:

```text
data/examples/
```

These files are small enough for the example notebooks to run without the full training dataset.
