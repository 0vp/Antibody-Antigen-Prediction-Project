# Shared environment for the pretraining stage on the Mila cluster.
#
# Source this before any pretraining command:  source scripts/pretrain/env.sh
#
# Mila storage policy (docs.mila.quebec/technical_reference/clusters/mila/storage):
#   $HOME    100 GB, daily backup   -> code, the virtualenv, small results
#   $SCRATCH 5 TB, no backup,
#            90-day unused cleanup  -> datasets, surface cache, run outputs
#   $SLURM_TMPDIR  node-local disk  -> per-job staging, cleared at job end
# Keeping dataset and Hub caches off $HOME is what protects the 100 GB quota.

if [ -z "${SCRATCH:-}" ]; then
  SCRATCH="/network/scratch/${USER:0:1}/${USER}"
fi

export PROJECT_DATA_ROOT="${PROJECT_DATA_ROOT:-$SCRATCH/Antibody-Antigen-Prediction-Project}"
export HF_HOME="$PROJECT_DATA_ROOT/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1

mkdir -p "$PROJECT_DATA_ROOT" "$HF_HOME"

# Release copy and derived artifacts. Nothing here is ever written by a training run
# except under runs/, which is created fresh per run.
export PRETRAIN_RELEASE="$PROJECT_DATA_ROOT/releases/v0.1.0"
export PRETRAIN_CACHE="$PROJECT_DATA_ROOT/cache"
export PRETRAIN_RUNS="$PROJECT_DATA_ROOT/runs"
