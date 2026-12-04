# Antibody-specific epitope prediction

The model predicts which antigen residues contact a given antibody. The report compares a surface model (A) with a surface-plus-atomic-graph model (B). [Project report](docs/project-report.md) · [Public dataset on Hugging Face (v0.1.0)](https://huggingface.co/datasets/triad/atomic-epitope-structures/tree/v0.1.0)

## Quick start

From the repository root, install the locked Python 3.12 environment with uv. For a quick CPU check, generate a tiny synthetic release and train for one epoch.

```sh
uv sync --locked --extra model
work=$(mktemp -d)
uv run python scripts/make_smoke_release.py --out "$work/data"
uv run python -m training.train --data-root "$work/data" --run-dir "$work/run" \
  --device cpu --epochs 1 --batch-size 2 --limit-train 4 --limit-eval 2 --warmup-steps 1 --seed 230224
uv run python -m training.train --data-root "$work/data" --run-dir "$work/run" \
  --device cpu --eval-checkpoint "$work/run/best.pt" --eval-split test --eval-out "$work/run/test.json"
```

## Train on the published data

Set `PROJECT_DATA_ROOT` to a large storage volume. These commands download the supervised release, train an atomic baseline, and write its held-out scores to `test.json`. Use a fresh run directory for each experiment.

```sh
export PROJECT_DATA_ROOT=/path/to/project-data
export HF_HOME="$PROJECT_DATA_ROOT/cache/huggingface"
data="$PROJECT_DATA_ROOT/releases/v0.1.0"
run="$PROJECT_DATA_ROOT/runs/atomic-s230224"
uv run --with huggingface_hub python scripts/download_release.py \
  --revision v0.1.0 --components supervised --local-dir "$data"
uv run python -m training.train --data-root "$data" --run-dir "$run" --seed 230224
uv run python -m training.train --data-root "$data" --run-dir "$run" \
  --eval-checkpoint "$run/best.pt" --eval-split test --eval-out "$run/test.json"
```

To reproduce the dataset table, run the following with jq. Each row gives the split, complex count, sequence-group count, and percentage of resolved antigen residues labeled positive.

```sh
jq -s 'map(select(.status == "complete")) | group_by(.split)[] |
  [.[0].split, length, (map(.group_id) | unique | length),
   (100 * (map(.epitope_residues) | add) / (map(.antigen_residues) | add))]' \
  "$data/manifests/examples.jsonl"
```

## Reproduce the reported A/B comparison

Build the supervised surface cache once. A uses `--branches surface`, B uses `--branches atomic+surface`, and both use `--surface-cache` and the same `--pretrained-surface` checkpoint. The reported seeds are 230224, 230225, and 230226, each with frozen and fine-tuned encoders. [Training options](docs/models/interaction-head.md) · [Pretraining runbook](docs/pretraining-runbook.md) · [Raw data processing](src/data/packaging/templates/PROCESSING.md)

```sh
uv run python scripts/benchmark/prepare_supervised_surfaces.py \
  --release "$data" --out "$PROJECT_DATA_ROOT/cache/supervised-surfaces-v1"
```

For exact replay, use the original source revision, per-arm configurations, input hashes, and referenced checkpoints from Mila. The public release supplies the data. If you already have the original per-seed `test.json` files, regenerate the summary directly from the downloaded run directory. [Run records](docs/project-report.md#10-reproduction)

```sh
uv run python scripts/benchmark/collect_results.py "$PROJECT_DATA_ROOT/runs/ab-11850662"
```

Run the tests with `uv run pytest -q`.
