#!/bin/bash
# Pretrain the atomic encoder on one GPU.
#
#   sbatch scripts/pretrain/train_job.sh                       # a fresh run
#   sbatch --export=ALL,RESUME=1,RUN=pretrain-001 scripts/pretrain/train_job.sh
#
# The run directory must not already exist unless RESUME=1, which is what stops a
# resubmission from overwriting a finished run's results.
#
# The 80 GB GPU is requested for activation memory: patch attention costs
# roughly G * M^2, so at max_patches = 4096 a batch of 8 chains peaks near 47 GB, which
# fits an a100l and does not fit an l40s. Objective A draws its negatives from the
# batch, so the larger batch is a direct quality gain, not just throughput.
#
# Note the GRES names differ in memory: a100l is 80 GB, plain a100 is only 40 GB.
#
# Partition. long allows 7 days and puts no per-user cap on CPUs or GPUs, so several of
# this project's jobs run beside each other; main caps one user at 8 CPUs and 2 GPUs in
# total, which serialised everything. The cost is preemption, which the --requeue and
# --signal settings below exist to survive.
#
# CPUs. An a100l node has 64 cores for 4 GPUs, so 16 is this job's fair share, and
# input preparation needs them: building one chain's patches and neighbourhoods costs
# far more than one optimiser step. Run 11710024 used 2 workers and left the A100 idle
# 83% of the time; 7 workers took the next run to 87.7% busy.
#
# For a preemption or time limit, --signal (without the
# B: prefix, so it reaches the srun step rather than the batch shell) lets the trainer
# checkpoint, and a requeued job passes --resume so it continues instead of dying on
# its own anti-overwrite rule.
#SBATCH --job-name=pretrain-surface
#SBATCH --partition=long
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=a100l:1
#SBATCH --mem=96G
# long allows 7 days. Ask for real headroom rather than a tight estimate: a generous
# limit costs only scheduling priority, while a short one throws away finished work. A
# 100,000-step run took 8.4 hours at 87.7% GPU utilisation, but preemption and requeue
# make the wall clock far less predictable than the step count.
#SBATCH --time=4-00:00:00
#SBATCH --requeue
# Ask for SIGTERM five minutes before the wall clock expires, so the loop can
# checkpoint. No B: prefix: with it Slurm signals only the batch shell, which does not
# forward to the srun step, and the trainer's handler would never run.
#SBATCH --signal=TERM@300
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

# A requeue re-enters this script with the same job id, so the run directory already
# exists. Without --resume the trainer would refuse it (mkdir(exist_ok=False)) and the
# job would die permanently at the first preemption. Resume on any restart, or when a
# directory is already there and the operator asked for it.
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -f "$OUT/state.pt" ]; then
  RESUME=1
fi
echo "Run dir: $OUT (resume=${RESUME:-0}, restart=${SLURM_RESTART_COUNT:-0})"

resume_args=()
if [ "${RESUME:-0}" = 1 ]; then resume_args=(--resume); fi

srun uv run python scripts/pretrain/pretrain_surface.py \
  --release "$PRETRAIN_RELEASE" \
  --cache "$PRETRAIN_CACHE/surfaces-v1" \
  --out "$OUT" \
  --workers "$((SLURM_CPUS_PER_TASK - 1))" \
  --validate-every "${VALIDATE_EVERY:-500}" --validation-batches "${VALIDATION_BATCHES:-32}" \
  "${resume_args[@]}" "$@"

status=$(uv run python -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "$OUT/config.json")
case "$status" in
  complete) echo "Finished: $(date)" ;;
  interrupted) scontrol requeue "$SLURM_JOB_ID" ;;
  *) echo "Unexpected trainer status: $status" >&2; exit 1 ;;
esac
