# Copyright (c) 2026 California Institute of Technology
# Author: Chenxi Kong, ckong@caltech.edu
# SPDX-License-Identifier: MIT

# Environment: neural-operator (`docs/neural_operator.yml`).

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neural_operators.models.registry import list_model_names, load_model_registry


def main(registry_file):
    repo_root = Path(__file__).resolve().parents[1]
    registry = load_model_registry(registry_file, base_dir=str(repo_root))
    for name in list_model_names(registry):
        entry = registry["models"][name]
        print(name + "\t" + entry.get("operator_type", ""))


if __name__ == "__main__":
    registry_file = sys.argv[1] if len(sys.argv) > 1 else None
    main(registry_file)
