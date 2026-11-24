#!/bin/bash
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --constraint=ampere|lovelace
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
set -euo pipefail
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
base="$SCRATCH/Antibody-Antigen-Prediction-Project"
release="$base/releases/v0.1.0"
resources="$base/benchmark-inputs-20261120"
pretrain="$base/runs/no-code-${PRETRAIN_JOB:?}"
out="$base/runs/supervised-no-code-$SLURM_JOB_ID"
py="$HOME/CODE/Antibody-Antigen-Prediction-Project/.venv/bin/python"
"$py" - "$pretrain/config.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
params = data["pretrain_config"]
assert data["status"] == "complete" and data["step"] == 100000
assert params["code_loss_weight"] == params["lambda_vq"] == 0
PY
cmp "$resources/cohort.json" docs/benchmarks/human-protein-pilot.json
args=(--data-root "$release" --cohort "$resources/cohort.json" --run-dir "$out" --device cuda --num-workers 2)
"$py" -u -m training.train "${args[@]}" --freeze-encoder --pretrained-encoder "$pretrain/model.pt" --epochs 5 --seed 230224 --warmup-steps 10 --batch-size 2 --width 64
"$py" -m training.train "${args[@]}" --eval-checkpoint "$out/best.pt" --eval-split test > "$out/test.json"
"$py" -u scripts/benchmark/paired_evaluation.py "$release" "$resources" "$base/runs/comparison-11807568" "$base/runs/comparison-11807611" "$out/paired.json" --no-code-run "$out"
