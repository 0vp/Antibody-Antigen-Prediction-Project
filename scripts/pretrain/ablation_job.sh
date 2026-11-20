#!/bin/bash
#SBATCH --job-name=pretrain-no-code
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a100l:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
py="$HOME/CODE/Antibody-Antigen-Prediction-Project/.venv/bin/python"
base="$SCRATCH/Antibody-Antigen-Prediction-Project"
case "${OBJECTIVE:-no-code}" in
    no-code) weight=0 ;;
    original) weight=1 ;;
    *) echo "Unsupported OBJECTIVE" >&2; exit 2 ;;
esac
run="$base/runs/${OBJECTIVE:-no-code}-$SLURM_JOB_ID"
srun "$py" -m pytest -q tests/test_pretrain_data.py -k seek_matches
"$py" scripts/pretrain/monitor_gpu.py --run "$run" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
srun "$py" scripts/pretrain/pretrain_surface.py \
    --release "$base/releases/v0.1.0" --cache "$base/cache/surfaces-v1" \
    --out "$run" --workers 7 --device cuda --validate-every 50 --validation-batches 4 \
    --set max_steps=200 --set warmup_steps=20 --set learning_rate=0.0001 \
    --set log_every=10 --set checkpoint_every=50 \
    --set "code_loss_weight=$weight" --set "lambda_vq=$weight"
"$py" scripts/pretrain/monitor_pretrain.py --run "$run"
