#!/bin/bash
#SBATCH --job-name=pretrain-no-code
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a100l:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --signal=TERM@300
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
case "${BUDGET:-pilot}" in
    pilot) steps=200; warmup=20; interval=50; validation=4; log=10 ;;
    full) steps=100000; warmup=500; interval=1000; validation=32; log=50 ;;
    *) echo "Unsupported BUDGET" >&2; exit 2 ;;
esac
run="$base/runs/${OBJECTIVE:-no-code}-$SLURM_JOB_ID"
resume=()
if [[ -f "$run/state.pt" && ${SLURM_RESTART_COUNT:-0} -gt 0 ]]; then resume=(--resume); fi
srun "$py" -m pytest -q tests/test_pretrain_data.py -k seek_matches
"$py" scripts/pretrain/monitor_gpu.py --run "$run" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
srun "$py" scripts/pretrain/pretrain_surface.py \
    --release "$base/releases/v0.1.0" --cache "$base/cache/surfaces-v1" \
    --out "$run" --workers 7 --device cuda --validate-every "$interval" --validation-batches "$validation" \
    --set "max_steps=$steps" --set "warmup_steps=$warmup" --set learning_rate=0.0001 \
    --set "log_every=$log" --set "checkpoint_every=$interval" \
    --set "code_loss_weight=$weight" --set "lambda_vq=$weight" "${resume[@]}"
"$py" scripts/pretrain/monitor_pretrain.py --run "$run"
status=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["status"])' "$run/config.json")
case "$status" in
    complete) ;;
    interrupted) scontrol requeue "$SLURM_JOB_ID" ;;
    *) echo "Unexpected status $status" >&2; exit 1 ;;
esac
