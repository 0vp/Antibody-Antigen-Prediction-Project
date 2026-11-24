#!/bin/bash
# Download and verify the release's pdb_redo component (53.0 GiB) onto $SCRATCH.
#
#   sbatch scripts/pretrain/download_job.sh
#
# Safe to requeue or resubmit: files whose size and SHA-256 already match the release
# inventory are skipped, so an interrupted transfer resumes instead of refetching.
#SBATCH --job-name=pdbredo-download
#SBATCH --partition=main-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/network/scratch/n/ngy/Antibody-Antigen-Prediction-Project/logs/%x-%j.out
#SBATCH --error=/network/scratch/n/ngy/Antibody-Antigen-Prediction-Project/logs/%x-%j.out

set -euo pipefail

echo "Date:     $(date)"
echo "Hostname: $(hostname)"
echo "Job:      ${SLURM_JOB_ID} (restart ${SLURM_RESTART_COUNT:-0})"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/pretrain/env.sh

srun uv run --no-project --with huggingface_hub python -I \
  scripts/pretrain/download_pdb_redo.py --workers 4

echo "Finished: $(date)"
