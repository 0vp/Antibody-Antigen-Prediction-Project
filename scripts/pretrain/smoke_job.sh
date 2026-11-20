#!/bin/bash
# End-to-end smoke test of the whole stage on a handful of real chains.
#
#   sbatch scripts/pretrain/smoke_job.sh
#
# Builds a throwaway surface cache from a few validation chains, trains on it for a
# few steps, and exports a per-residue matrix from the resulting checkpoint. Run this
# once on a new machine, or after changing the data or model code, before committing a
# multi-hour precompute or a multi-day training run to the queue.
#
# It needs a compute node rather than a login shell or an interactive session: surface
# generation holds a few hundred megabytes per worker.
#SBATCH --job-name=pretrain-smoke
#SBATCH --partition=main-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/network/scratch/n/ngy/Antibody-Antigen-Prediction-Project/logs/%x-%j.out
#SBATCH --error=/network/scratch/n/ngy/Antibody-Antigen-Prediction-Project/logs/%x-%j.out

set -euo pipefail

echo "Date:     $(date)"
echo "Hostname: $(hostname)"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/pretrain/env.sh

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

CHAINS="${CHAINS:-8}"
STEPS="${STEPS:-10}"
WORK="$PROJECT_DATA_ROOT/smoke/$SLURM_JOB_ID"
rm -rf "$WORK"
mkdir -p "$WORK"

# The cache must cover the split the trainer reads, which is `train`; building a
# validation-only cache here is what the first version of this script got wrong.
echo "=== 1/3 building a $CHAINS-chain surface cache"
uv run python scripts/pretrain/prepare_pretrain_surfaces.py \
  --release "$PRETRAIN_RELEASE" --out "$WORK/cache" \
  --splits train --workers 2 --limit "$CHAINS"

echo "=== 2/3 training for $STEPS steps"
uv run python scripts/pretrain/pretrain_surface.py \
  --release "$PRETRAIN_RELEASE" --cache "$WORK/cache" --out "$WORK/run" \
  --workers 0 --device cpu --min-coverage 0 --allow-no-validation \
  --set "max_steps=$STEPS" --set warmup_steps=2 --set log_every=1 \
  --set "checkpoint_every=$STEPS" --set graphs_per_batch=2

echo "=== 3/3 exporting per-residue features from the checkpoint"
uv run python - "$WORK/run" "$PRETRAIN_RELEASE" <<'PY'
import json
import sys
from pathlib import Path

from data.packaging.reader import ReleaseReader

from pretrain.export import residue_features, residue_identity

run, release = Path(sys.argv[1]), Path(sys.argv[2])
with (release / "manifests/pdb_redo.jsonl").open() as stream:
    for line in stream:
        record = json.loads(line)
        if record.get("status") == "complete" and record.get("split") == "train":
            break
with ReleaseReader(release) as reader:
    graph = reader.read_artifact(record["artifacts"]["graph"])
    metadata = reader.read_artifact(record["artifacts"]["metadata"])

features = residue_features(run, graph, metadata, chain_id=record["chain_id"])
identity = residue_identity(metadata)
width = json.loads((run / "config.json").read_text())["feature_dim"]
assert features.shape == (len(identity), width), (features.shape, len(identity), width)
assert features.isfinite().all()
print(f"exported {record['chain_id']}: {tuple(features.shape)}, gnn_dim = {width}")
PY

echo "=== metrics"
cat "$WORK/run/metrics.jsonl"
echo "smoke test passed; removing $WORK"
rm -rf "$WORK"
echo "Finished: $(date)"
