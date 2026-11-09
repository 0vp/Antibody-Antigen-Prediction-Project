#!/bin/bash
# Pretrain the atomic encoder on one GPU.
#
#   sbatch scripts/pretrain/train_job.sh                       # a fresh run
#   sbatch --export=ALL,RESUME=1,RUN=pretrain-001 scripts/pretrain/train_job.sh
#
# The run directory must not already exist unless RESUME=1, which is what stops a
# resubmission from overwriting a finished run's results.
#
# Partition choice: main gives 2 GPUs, 8 CPUs and 48G for up to 5 days and outranks
# long in preemption. One L40S is enough here - the model is small and the step is
# dominated by dataloading - so a single GPU with as many loader workers as the
# partition allows is the right shape. long would give more resources but is
# preemptible; this job handles preemption anyway, so either works.
#SBATCH --job-name=pretrain-surface
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=l40s:1
#SBATCH --mem=48G
#SBATCH --time=5-00:00:00
#SBATCH --requeue
# Ask for SIGTERM five minutes before the wall clock expires, so the loop can
# checkpoint. The trainer latches the signal and saves at the next step boundary.
#SBATCH --signal=B:TERM@300
#SBATCH --output=/network/scratch/n/ngy/Antibody-Antigen-Prediction-Project/logs/%x-%j.out
#SBATCH --error=/network/scratch/n/ngy/Antibody-Antigen-Prediction-Project/logs/%x-%j.out

set -euo pipefail

echo "Date:     $(date)"
echo "Hostname: $(hostname)"
echo "Job:      ${SLURM_JOB_ID} (restart ${SLURM_RESTART_COUNT:-0})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/pretrain/env.sh

# Each dataloader worker builds patches and neighbourhoods with scipy; keeping the
# per-process thread count at one stops the workers from fighting over the cores.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

RUN="${RUN:-pretrain-${SLURM_JOB_ID}}"
OUT="$PRETRAIN_RUNS/$RUN"

srun uv run python scripts/pretrain/pretrain_surface.py \
  --release "$PRETRAIN_RELEASE" \
  --cache "$PRETRAIN_CACHE/surfaces-v1" \
  --out "$OUT" \
  --workers "$((SLURM_CPUS_PER_TASK - 1))" \
  --validate-every 2000 \
  ${RESUME:+--resume}

echo "Finished: $(date)"
