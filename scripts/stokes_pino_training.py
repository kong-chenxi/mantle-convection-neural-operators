# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neural_operators.training.train_stokes_pino import train_stokes_pino


def main(config_file):
    with open(config_file, "r") as f:
        config = json.load(f)

    train_stokes_pino(config)


if __name__ == "__main__":
    main(sys.argv[1])
