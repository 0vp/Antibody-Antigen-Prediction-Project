#!/bin/bash
#SBATCH --job-name=verify-exports
#SBATCH --partition=main
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
base="$SCRATCH/Antibody-Antigen-Prediction-Project"
cd "$base/full-preparation-20261114"
export PYTHONPATH="$PWD/src:$PWD/tests"
export OMP_NUM_THREADS=1
py="$HOME/CODE/Antibody-Antigen-Prediction-Project/.venv/bin/python"
"$py" - "$base/runs/full-11710024" <<'PY'
import sys
import tempfile
from pathlib import Path

import torch
from pretrain.export import residue_features
from test_pretrain_export import synthetic_payload

run = Path(sys.argv[1])
graph, metadata, _ = synthetic_payload()
outputs = []
for name in ("best-model.pt", "model.pt"):
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory)
        (checkpoint / "config.json").symlink_to(run / "config.json")
        (checkpoint / "model.pt").symlink_to(run / name)
        output = residue_features(checkpoint, graph, metadata, device="cuda")
        outputs.append(output)
        print(name, tuple(output.shape), "finite", output.isfinite().all().item())
assert not torch.allclose(*outputs), "exports give indistinguishable features"
PY
