# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neural_operators.data.random_fields import create_random_temperature_fields


def main(config_file):
    with open(config_file, "r") as f:
        config = json.load(f)

    create_random_temperature_fields(config)


if __name__ == "__main__":
    main(sys.argv[1])
