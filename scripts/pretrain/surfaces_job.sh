#!/bin/bash
# Precompute molecular surfaces for every pdb_redo train/validation chain.
#
#   sbatch scripts/pretrain/surfaces_job.sh                          # full run
#   sbatch --export=ALL,LIMIT=24 scripts/pretrain/surfaces_job.sh    # smoke test
#
# Measured at 16.3 CPU-seconds per chain on a cn-m node, so the 281,890 train and
# validation chains cost about 1,280 CPU-hours. Thirty-two array tasks of eight workers
# are 256 cores, finishing in roughly five hours, and small tasks schedule into gaps
# instead of waiting for a whole node.
#
# Partition choice: long-cpu, not main-cpu. The main-cpu QOS caps a user at cpu=8 in
# total, so only one task would ever run; the long-cpu QOS sets no CPU limit. long-cpu
# is preemptible, which is harmless here because the job resumes by skipping chains
# already present in its part manifest. Each task owns an interleaved slice of the chains
# and writes its own self-contained part directory, so tasks never contend for a shard
# or a manifest. Safe to resubmit: finished chains are skipped.
#
# The part layout depends on the partitioning, which is records[shard_index::shard_count].
# By default shard_count is the array size, so a FULL resubmission of --array=0-31 is
# self-consistent. To resubmit only some tasks, pin the partitioning explicitly:
#
#   sbatch --array=16,23,24 --export=ALL,SHARD_COUNT=32 scripts/pretrain/surfaces_job.sh
#
# Without SHARD_COUNT the array size would become the stride and the tasks would own a
# different set of chains than the part directories they write into.
#SBATCH --job-name=pretrain-surfaces
#SBATCH --partition=long-cpu
#SBATCH --array=0-31
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=/network/scratch/n/ngy/Antibody-Antigen-Prediction-Project/logs/%x-%A_%a.out
#SBATCH --error=/network/scratch/n/ngy/Antibody-Antigen-Prediction-Project/logs/%x-%A_%a.out

set -euo pipefail

echo "Date:     $(date)"
echo "Hostname: $(hostname)"
echo "Task:     ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT} (restart ${SLURM_RESTART_COUNT:-0})"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/pretrain/env.sh

# Each worker process must stay single-threaded; parallelism comes from the pool.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

OUT="$PRETRAIN_CACHE/surfaces-v1/part-${SLURM_ARRAY_TASK_ID}"

srun uv run python scripts/pretrain/prepare_pretrain_surfaces.py \
  --release "$PRETRAIN_RELEASE" \
  --out "$OUT" \
  --workers "${SLURM_CPUS_PER_TASK}" \
  --shard-count "${SHARD_COUNT:-$SLURM_ARRAY_TASK_COUNT}" \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  ${LIMIT:+--limit "$LIMIT"}

echo "Finished: $(date)"
