# Surface-conditioned atomic pretraining: how to run it

The stage pretrains the **atomic encoder** on the unlabeled `pdb_redo` component so its
per-residue features carry the geometry and chemistry of the molecular surface. It is
self-supervised: no contact labels, no epitope labels, no ESM2 embeddings, no `sabdab2`
data, and never the withheld `test` split.

The entire handoff to the supervised model is one function:

```python
from pretrain.export import residue_features

features = residue_features(ckpt_dir, graph_npz, metadata)  # float32 [R, D]
```

Row `k` describes `metadata["residues"][k]`, the same table the supervised `gather`
walks, so `features.shape[0] == plm.shape[0]` and the fusion layer's `gnn_dim` is the
`feature_dim` recorded in the checkpoint's `config.json`.

## Storage on the Mila cluster

Following `docs.mila.quebec`:

| Location | Holds | Why |
| --- | --- | --- |
| `$HOME` (100 GB, backed up) | this repository and `.venv` | code and libraries |
| `$SCRATCH/Antibody-Antigen-Prediction-Project` (5 TB, no backup, 90-day cleanup) | release copy, surface cache, run outputs | large, regenerable |
| `$SLURM_TMPDIR` | nothing yet | per-job scratch, cleared at job end |

`scripts/pretrain/env.sh` sets `PROJECT_DATA_ROOT`, `HF_HOME`, `PRETRAIN_RELEASE`,
`PRETRAIN_CACHE` and `PRETRAIN_RUNS`. Source it before every command. It deliberately
puts the Hugging Face cache on `$SCRATCH`: a 53 GiB download into `$HOME` would consume
half that quota.

Nothing in this stage writes to the release directory, and a training run writes only
inside its own `runs/<name>/`.

## Running the stage

### 1. Download the component (done: 53.0 GiB, 227 files)

```sh
source scripts/pretrain/env.sh
sbatch scripts/pretrain/download_job.sh
```

Pinned to dataset commit `064869a9c20b9fe00380e7b2c592ad883a555599`, the ready marker
of tag `v0.1.0`; a tag can move, a commit cannot. Every file's size and SHA-256 are
checked against the release's own `manifests/export-files.json` before the receipt is
written. Re-running skips files that already verify, so an interrupted transfer
resumes.

### 2. Precompute surfaces (~1,280 CPU-hours)

```sh
sbatch scripts/pretrain/surfaces_job.sh
```

32 array tasks of 8 workers each. The partition is **`long-cpu`, not `main-cpu`**: the
`main-cpu` QOS caps a user at `cpu=8` in total, so only one task would ever run, while
`long-cpu` sets no CPU limit. `long-cpu` is preemptible, which is harmless because each
task resumes by skipping chains already in its part manifest.

Each task owns an interleaved slice of the chains and writes a self-contained
`part-N/` directory, so tasks never contend for a shard or a manifest. **Changing
`--array` means starting a fresh output directory**, or chains cached under one
partitioning would be rebuilt into a different part; `read_cache_records` raises if it
ever finds a chain in two parts.

### 2b. Smoke-test the whole stage first

```sh
sbatch scripts/pretrain/smoke_job.sh
```

Builds a throwaway cache from a few real validation chains, trains for ten steps and
exports a per-residue matrix from the resulting checkpoint. Run it on a new machine, or
after changing data or model code, before committing a multi-hour precompute or a
multi-day run to the queue. It needs a compute node: surface generation holds a few
hundred megabytes per worker, so a login shell or a small interactive allocation will
be killed.

### 3. Pretrain

```sh
sbatch scripts/pretrain/train_job.sh
sbatch --export=ALL,RESUME=1,RUN=pretrain-001 scripts/pretrain/train_job.sh   # continue
```

`--out` must not already exist unless resuming, so a resubmission cannot overwrite a
finished run. The job asks Slurm for `SIGTERM` five minutes before its limit; the loop
latches the signal, checkpoints at the next step boundary and marks the run
`interrupted`, never `complete`.

A finished run directory holds `model.pt` (atomic encoder and export head only),
`state.pt` (full resumable state), `config.json`, `inputs.sha256` and `metrics.jsonl`.

### 4. Check it learned something

```sh
uv run python scripts/pretrain/probe_pretrain.py --steps 600
```

The probe trains on synthetic molecules and scores **held-out** ones on the three
targets the data defines rather than the model: patch geometry, curvature and
chemistry. Measured: curvature 0.388 → 0.001, chemistry 0.292 → 0.026, Chamfer
5.392 → 3.853. It exits non-zero if those fail to improve.

## Costs measured, not estimated

| Step | Measured | Total |
| --- | --- | --- |
| Download | 53.0 GiB in ~11 min, 4 threads | one-off |
| Surface generation | 16.3 CPU-s per chain on a `cn-m` node | ~1,280 CPU-hours for 281,890 chains |
| Surface size | ~4,600 points per 1,294-atom chain | ~900 patches at `downsample_ratio = 0.2` |

Generation was optimised from 52 s to about 6 s per chain at `sigma = 1.0` (active-set
projection, a fused `einsum` in place of `np.linalg.norm`, vectorised deduplication and
curvature). The chosen `sigma = 0.3` costs more per chain but tracks the true
solvent-accessible surface; see the deviations note.

## Where the parameters come from

Every tunable lives in `src/pretrain/config.py`, and each field is tagged:

* `[spec]` — fixed by the design specification's appendix;
* `[tuned]` — changed from it, with the measurement in
  [`pretrain_deviations.md`](pretrain_deviations.md);
* `[impl]` — an engineering knob the specification and the paper leave open, chosen and
  justified in the field's own docstring.

No tunable is hard-coded at a call site. Override one explicitly at launch with
`--set name=value`, which is recorded verbatim in the run's `config.json`; an unknown
field or an uncoercible value fails immediately.

## Tests

```sh
uv run pytest -m "not slow"   # 152 tests, ~36 s
uv run pytest                 # adds the real-release and subprocess tests
```

The suite asserts values and invariants, not types: the single-carbon surface oracle at
3.10 Å, the two-atom neck at 3.48 Å, curvature's `R^2/(4r^2)` sphere law, SE(3)
invariance and permutation equivariance of the atomic encoder, InfoNCE's `log M`,
the quantiser's closed-form gradient, an exact masked fraction, the export row
alignment against real release metadata, and a loss that strictly falls over 20 steps
on memorisable data.

## What this stage does not claim

The surface is the offset level set of the atom spheres: internal cavities are included,
since no solvent-reachability flood fill is applied. Hydrogen-bond typing is by element
(nitrogen donates, oxygen accepts), so hydroxyls and histidine nitrogens, which are
really both, are scored by element alone. A surface generated on one machine matches one
generated on another to float32 precision, not bit-for-bit: cross-architecture
differences of about 7e-7 Å were measured on one point in 4,245.
