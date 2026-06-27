# Installation

Install the repository as an editable research package:

```bash
git clone https://github.com/kong-chenxi/mantle-convection-neural-operators.git
cd mantle-convection-neural-operators
python -m pip install -e .
```

The codebase has two dependency stacks:

1. **Neural-operator environment**  
   Used for model loading, forward integration, Stokes PINO inference, reverse convection examples, inversion demos, and most notebooks.

2. **Numerical reproducibility environment**  
   Used for Underworld-based forward convection and negative-buoyancy numerical workflows.

Each script and notebook states the required environment near the top.

This repository includes:

```text
docs/neural_operator.yml
docs/numerical.yml
```

The first file contains the neural-operator and basic scientific Python stack. The second file contains the numerical reproducibility stack, including Underworld.

## Suggested Editable Install

After creating the appropriate conda environment:

```bash
python -m pip install -e .
```

For notebook use, if you are using your own environment and still need notebook support, run:

```bash
python -m pip install -e ".[notebooks]"
```

If you create the environment from `docs/neural_operator.yml`, the notebook dependencies are already included. In that case, only run:

```bash
python -m pip install -e .
```


## Notes

The Underworld workflows are optional for users who only want to load pretrained neural operators and run examples. Users who want to regenerate numerical training data should use the numerical environment and read [numerical_convection.md](numerical_convection.md).
