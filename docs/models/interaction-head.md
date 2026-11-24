# Partner-conditioned interaction head

Owner: interaction head (`models`, `evaluation`), plus shared training orchestration.
This document is the run guide for whoever executes the jobs.

## What this is

Given an antibody graph and an antigen graph, the model predicts, for every resolved
antigen residue, whether that specific antibody contacts it. The question is
antibody specific: antigen residues are attention queries and antibody residues are
keys and values, so swapping the antibody changes the prediction.

| Module | Contents |
| --- | --- |
| `models/features.py` | Release dictionaries to NumPy feature blocks (NumPy only) |
| `models/encoder.py` | Relational atomic GNN and residue pooling, shared by both partners |
| `models/heads.py` | Multi-head cross-attention blocks, epitope and contact outputs |
| `models/losses.py` | Masked joint objective |
| `evaluation/metrics.py` | AUPRC, F1, MCC with explicit support and coverage |
| `training/dataset.py` | Dataset, batching, label-mask policy, parent-aware sampling |
| `training/train.py` | Training and evaluation CLI |

Outputs per batch: `epitope_logits` `[B, Rg]` and `contact_logits` `[B, Ra, Rg]`.
The objective follows the proposals, `L = L_contact + lambda * L_epitope`, with
`--epitope-weight` as lambda and `--contact-weight 0` for the epitope-only ablation.

Multi-head appears in two places. The cross-attention blocks use standard multi-head
attention over antibody residues. The contact scorer is separately multi-head: each
head owns a query/key projection pair and scores all residue pairs, and a learned
combination merges the per-head score matrices, so different heads can specialize.

## Install

Training dependencies are an explicit extra; preprocessing stays framework free.

```bash
uv sync --locked --extra model
```

On a CUDA machine install the matching build if the default wheel is wrong for the
driver. The development dependency group also includes torch for the test suite.

## Smoke test before paying for a GPU

This writes a tiny synthetic release in the real wire format and trains on it. The
numbers are meaningless by construction. Never report them.

```bash
uv run python scripts/make_smoke_release.py --out /tmp/smoke-release
```

```bash
uv run python -m training.train --data-root /tmp/smoke-release --run-dir /tmp/smoke-run --epochs 2 --batch-size 2 --device cpu --warmup-steps 5
```

## Get the data

The supervised subset only; the full tag is about 67 GB because of PDB-REDO.

```bash
uv run --with huggingface_hub python scripts/download_release.py --local-dir "$PROJECT_DATA_ROOT/downloads/v0.1.0-supervised-augmented"
```

Set `HF_HOME` and `HF_XET_CACHE` onto the large volume first. Check that
`release.json` says `status: ready` and `published: true`, and record the tag and
commit next to every result.

## Train

```bash
uv run python -m training.train --data-root "$RELEASE_ROOT" --run-dir "$PROJECT_DATA_ROOT/runs/head-v1" --epochs 20 --batch-size 4 --device auto
```

The run directory receives `config.json`, `metrics.jsonl`, `best.pt` and `best.json`.
The best checkpoint is selected on validation epitope AUPRC, with early stopping
after `--patience` epochs without improvement.

Score the held-out test split once, reusing the threshold chosen on validation:

```bash
uv run python -m training.train --data-root "$RELEASE_ROOT" --run-dir "$PROJECT_DATA_ROOT/runs/head-v1" --eval-checkpoint "$PROJECT_DATA_ROOT/runs/head-v1/best.pt" --eval-split test
```

Start with `--limit-train 32 --limit-eval 16 --epochs 2` on the real release to
measure throughput and peak memory before launching the full job.

### Options that matter

| Flag | Effect |
| --- | --- |
| `--label-policy observed\|strict` | Which residues are scored at all; see below |
| `--contact-weight 0` | Epitope-only ablation |
| `--no-plm` | Structure-only ablation, drops frozen ESM2 features |
| `--no-cdr` | Drops antibody CDR annotation |
| `--use-augmentation` | Adds training-only chi1 views with parent-aware sampling |
| `--pretrained-encoder PATH --freeze-encoder` | Load an atomic export with its sibling config.json and freeze its atomic encoder and projection |
| `--random-atomic-config RUN --freeze-encoder` | Same architecture and fusion with random atomic weights |
| `--esm-only` | Only ESM residue embeddings enter the shared interaction head |
| `--pdb-disjoint-validation` | Secondary sensitivity analysis, 516 validation examples |

## Label masks are a policy, not a fact

Observed contacts are reliable positives. A residue with missing atoms can hide a
contact, so a non-contact is not automatically a negative.

- `observed` scores every represented resolved residue. More support, weaker negatives.
- `strict` scores negatives only where completeness makes a negative meaningful, and
  always keeps observed positives.

Report which policy produced a number, together with the support and coverage fields
the metrics emit. A strict mask can be positive-only for an example; per-example
AUPRC is then undefined, excluded from the mean and reflected in
`epitope_auprc_coverage`. Do not report negative-class performance from positive-only
data, and keep zero-contact examples in the pooled metrics.

## Split discipline

The published split is primary. Validation and test stay canonical: augmented views
are training only and are never resplit. `--pdb-disjoint-validation` drops the two
shared-deposition validation examples as an explicitly secondary analysis; it does
not replace the 518-example primary result.

## Verified so far

On the synthetic fixture: training, evaluation and checkpointing run on CPU and MPS,
with and without sequence features, CDR, augmentation and loader workers; the
pretrained-encoder path loads; the model reaches AUPRC 1.0 overfitting two examples,
so gradients reach both outputs. `average_precision`, `f1_score`, `mcc` and
`best_f1_threshold` match scikit-learn to floating-point tolerance, including tied
scores. Nothing here has been run on the real release yet, so no scientific claim
is made and no throughput number is available.

## Known gaps

- No surface branch. The published release has SASA, which is accessibility, not
  surface geometry, and ships no point cloud or mesh.
- The step-10,000 and step-100,000 exports each contain 47 state tensors. On a synthetic graph their supervised adapter outputs matched the original exported features exactly on CPU. Downstream transfer performance still requires a matched benchmark.
- No WALLE baseline implementation yet; the proposals require retraining it on the
  same split for a comparable number.
- Metrics are pooled in memory, which is fine at this dataset size.
