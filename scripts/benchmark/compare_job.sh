#!/bin/bash
#SBATCH --job-name=surface-comparison
#SBATCH --partition=main
#SBATCH --array=0-5%2
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --constraint=ampere|lovelace|turing
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:30:00
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/src"
base="$SCRATCH/Antibody-Antigen-Prediction-Project"
release="$base/releases/v0.1.0"
resources="$base/benchmark-inputs-20261120"
run="$base/runs/comparison-$SLURM_ARRAY_JOB_ID"
py="$HOME/CODE/Antibody-Antigen-Prediction-Project/.venv/bin/python"
pretrain="$base/runs/full-11710024"
mkdir -p "$run"
case "$SLURM_ARRAY_TASK_ID" in
    0) exec "$py" -u scripts/benchmark/surface_baseline.py "$release" "$resources/cohort.json" "$resources/surfformer_v1.py" "$run/surface" ;;
    5) exec "$py" -u scripts/benchmark/surface_baseline.py "$release" "$resources/cohort.json" "$resources/surfformer_v1.py" "$run/surface-pretrained" --author-weights "$resources/light_pretrain.pt" ;;
    1) name=atomic-10k; flags=(--freeze-encoder --pretrained-encoder "$pretrain/best-model.pt") ;;
    2) name=atomic-100k; flags=(--freeze-encoder --pretrained-encoder "$pretrain/model.pt") ;;
    3) name=atomic-random; flags=(--freeze-encoder --random-atomic-config "$pretrain") ;;
    4) name=esm-only; flags=(--esm-only) ;;
esac
args=(--data-root "$release" --cohort "$resources/cohort.json" --run-dir "$run/$name" --device cuda --num-workers 2)
"$py" -u -m training.train "${args[@]}" "${flags[@]}" --epochs 5 --seed 230224 --warmup-steps 10 --batch-size 2 --width 64
"$py" -m training.train "${args[@]}" --eval-checkpoint "$run/$name/best.pt" --eval-split test > "$run/$name/test.json"
