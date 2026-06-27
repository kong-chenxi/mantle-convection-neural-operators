# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: numerical reproducibility (`docs/numerical.yml`).

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from numerical.uw_integrator import run_underworld_convection


def main(config_file):
    with open(config_file, "r") as f:
        config = json.load(f)

    if len(sys.argv) > 2:
        config.setdefault("run", {})["run_note"] = sys.argv[2]
    if len(sys.argv) > 3:
        config.setdefault("run", {})["data_vol"] = int(sys.argv[3])
    if len(sys.argv) > 4:
        config.setdefault("run", {})["no_begin"] = int(sys.argv[4])

    config["_repo_root"] = str(Path(__file__).resolve().parents[1])
    run_underworld_convection(config)


if __name__ == "__main__":
    main(sys.argv[1])
