# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: numerical reproducibility (`docs/numerical.yml`).

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tools.transfer_npy_to_h5 import transfer_npy_to_h5


def main(config_file):
    with open(config_file, "r") as f:
        config = json.load(f)

    config["_repo_root"] = str(Path(__file__).resolve().parents[1])
    transfer_npy_to_h5(config)


if __name__ == "__main__":
    main(sys.argv[1])
