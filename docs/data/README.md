# Verified structural data handoff

All preprocessing, validation and publication run on the VM. The Mac is used only for
low-memory file transfers. Large local artifacts belong on the mounted Samsung T9 under
`PROJECT_DATA_ROOT`; cloud artifacts use the existing configurable VM data root. Use uv
and the pinned Python/dependency lock. Model training is a separate consumer stage.

The public dataset is `triad/atomic-epitope-structures`. The immutable
`v0.1.0-supervised` tag is ready with 6,150 observed complexes and 6,090 ESM2 sequences.
`v0.1.0-supervised-augmented` is ready with 9,314 training views from 4,658 parents,
4 explicit excluded attempts and unchanged canonical validation/test data. The full
[`v0.1.0` release](https://huggingface.co/datasets/triad/atomic-epitope-structures/tree/v0.1.0)
is ready with all four components, including 294,801 PDB-REDO graphs. Its 427 immutable
files total 67,624,966,303 bytes; ready commit is
`064869a9c20b9fe00380e7b2c592ad883a555599`. All 315,336 eligible pretraining chains
are accounted for, including 20,535 explicit quarantines. A tag's `release.json` is authoritative: require `status: ready` and
`published: true`, and pin its tag/commit. A live `releases/v0.1.0-draft` build is not a
training release. Publication writes readiness only after remote hashes and sample reads pass.

## Independently selectable components

| Component | Authoritative index | Data |
| --- | --- | --- |
| `sabdab2` | `manifests/examples.jsonl` | Canonical partner graphs, mappings, 4 Å labels and CDR |
| `pdb_redo` | `manifests/pdb_redo.jsonl` | Unlabeled chain graphs with frozen sequence/source guards |
| `embeddings` | `shared/embeddings/index.jsonl` | Frozen ESM2 t33 650M features for both supervised partners |
| `augmentation` | `manifests/augmentations.jsonl` | Training-only sidechain-chi1-v1 local structural variants |

JSONL preserves source optional fields and is authoritative. Parquet indices expose
metadata for convenience, with separate HF configurations and an `index` split; filter the
actual row `split` and `status`. Canonical/augmented Parquet fidelity corrections add union
keys and lossless `source_record_json` so missing, explicit null and empty lists remain
recoverable, including nested objects. Original JSONL and numerical payloads are unchanged;
the original `v0.1.0-supervised` Parquet omitted the optional
`case_collision_source_verified` and `quality_flags` columns. Its JSONL was complete;
the corrected `v0.1.0-supervised-augmented` and later tags retain both. Older tags remain immutable. Fidelity reports record old/new hashes and code.

Graphs are compressed non-pickle NPZ members of moderate TAR shards. JSON metadata can be
losslessly `.json.gz` compressed. Every artifact reference includes relative shard/member
and SHA-256; inventories hash the whole files. Use one `ReleaseReader` per loader worker.
The loader removes provenance input rotations and never implicitly merges augmentation.
No point cloud/mesh, AlphaFold prediction, AbCDR-ESM2 extension, trained model, energy-ranked
or thermodynamic ensemble is supplied. SASA is accessibility, not surface geometry.

## Consume canonical and training variants separately

Install the repository with `uv sync --locked`; download scripts can use
`uv run --with huggingface_hub python script.py`. Set an existing storage root, configure
Hub/Xet caches there before importing HF, and pass an explicit download `local_dir`.
Download indices first, then the unique shard paths referenced by selected rows. Source
snapshots, schemas, processing guides and licenses accompany each export.

```python
import json
from pathlib import Path
from data.packaging.reader import ReleaseReader

root = Path("/your/downloaded/verified/release")


def records(name):
    with (root / name).open() as stream:
        yield from map(json.loads, stream)


canonical = list(records("manifests/examples.jsonl"))
train = [r for r in canonical if r["split"] == "train"]
validation = [r for r in canonical if r["split"] == "validation"]
test = [r for r in canonical if r["split"] == "test"]
variants = [
    r for r in records("manifests/augmentations.jsonl") if r["status"] == "complete"
]  # all train; failed views are explicit
with ReleaseReader(root) as reader:
    ordinary = reader.load_example(train[0])
    augmented = reader.load_example(variants[0])
    # Use variant parent_id/embedding_parent_id and unchanged chain sequence hashes
    # to reuse the parent's cached sequence features. QC provenance is not encoder input.
```

Keep canonical validation/test fixed, use parent-aware training weights/sampling, and never
randomly resplit augmented rows. Epitope AUPRC is primary; report common masks/splits and
F1/MCC/contact AUPRC as applicable. Include zero-contact examples in pooled metrics and
state handling/coverage for undefined per-example metrics. Strict masks can be positive-only
and check internal rather than full terminal antibody coverage; they are operational
uncertainty views, not guaranteed biological negatives.

For pretraining, filter `status == complete` in `manifests/pdb_redo.jsonl`, then read
`reader.read_artifact(record["artifacts"]["graph"])` and its metadata independently.
PDB-REDO has no contact labels or SASA; missing optional features are not measured zeros.
Frozen historical membership/decontamination and actual current coordinate acquisition
are distinct provenance layers. Source hashes and exact-source archives preserve mutable
upstream bytes. No raw mirror, model weights or scratch MMseqs data are in the curated export.

## Augmentation acceptance and scope

Production accounts for 9,318 requested views over 4,659 training parents: 9,314 accepted
views cover 4,658 parents; four failed views remain documented. It reuses canonical labels,
CDR, unchanged partner and sequence features, storing only changed graph/mapping/provenance
under `sabdab2/augmentations/sidechain-chi1-v1/`. Spatial relations and SASA are refreshed.
Full observed 4 Å contact matrices are preserved. Clash claims use the declared 0.02 Å
proxy tolerance in the available coherent first-model source environment, not an absolute
all-environment or energy claim. Geometry replay/contact/clash checks cover all accepted
views; independent SASA recomputation is sampled (64). No MolProbity/MD/AF/SOTA performance
certification is claimed. Separate scientific and packaging gates must both pass.

## Freeze and publish

The exporter uses an explicit allowlist of completed indexed shards, selected manifests,
reports, source provenance and exact processing-code/dependency snapshots. Smoke outputs,
raw mirrors, intermediate examples, transfer archives, credentials and partial files are
excluded. An independent scientific aggregate binds exact chosen indices/counts; component
audits and fidelity reports must also be fresh. Mutable readiness/publication controls are
excluded from the immutable inventory; the ready marker pins the inventory and data commit.

```sh
uv run python -m data.packaging.aggregate --data-root "$PROJECT_DATA_ROOT" --components sabdab2 embeddings augmentation --write
uv run python -m data.packaging.export --data-root "$PROJECT_DATA_ROOT" --release-id v0.1.0-draft --export-id v0.1.0-supervised-augmented --components sabdab2 embeddings augmentation --write
uv run --with huggingface_hub python -m data.packaging.publish --data-root "$PROJECT_DATA_ROOT" --release-id v0.1.0-supervised-augmented --revision supervised-augmented-v0.1.0 --publish
```

The final full release selected all four components after PDB production, streamed Parquet,
independent science, source integrity and final crosscomponent lineage audits passed. Final
main remains separate from earlier preview tags. Validate the generated DatasetCard using
the real HF API before publication. Public storage remains subject to host policy; use
measured release sizes. Keep source-specific attribution and terms in `LICENSES.md`.

## Local review and exact raw sources

The complete supervised/embedding/augmentation preview was downloaded to
`$PROJECT_DATA_ROOT/downloads/v0.1.0-supervised-augmented/`, with an explicit transfer
receipt. The large PDB-REDO graph corpus is available on demand from the full HF release;
it was not mirrored back to the Mac. Local live draft directories are not the final release.

The separately ready
[`pdb-redo-source-2026-11-06` tag](https://huggingface.co/datasets/triad/atomic-epitope-structures/tree/pdb-redo-source-2026-11-06)
preserves the exact 130,008 selected raw CIFs in a 38,592,339,844-byte Zstandard TAR.
Its independent audit streamed and verified every coordinate payload against the frozen
source hash inventory. The archive SHA-256 is
`ed7846f20f326bdeb2aee5d00fb7f1be573be25517c2a0382a291ff3fb3a7259`.
Its separate `source-snapshot.json` must say ready/published; ready commit is
`c259d7fd179845eb48d7cdfa9b72d27a7e9d2845`. This is the processed corpus's source
subset, distinct from the earlier full Nov 5 raw mirror on T9. Download/extract it only
when reproducing preprocessing, on suitably provisioned storage and compute.


## Shared-deposition validation limitation

The frozen sequence-group split is not completely PDB-deposition-disjoint. Exactly two
source entries, [6ITC](https://www.rcsb.org/structure/6ITC) and
[8YA0](https://www.rcsb.org/structure/8YA0), contribute distinct entity pairs across
train/validation: antibody C → antigen A in training group 2 and antibody V → antigen E
in validation group 1092. Actual full-chain sequence hashes and declared groups have no
cross-split overlap; the official test set has no source PDB-ID overlap with either.
This does not establish independence of every deposition context or remote structural family.

Preserve the published primary split. As an explicitly secondary PDB-disjoint validation
sensitivity analysis, exclude `pdb_00006itc_V_+` and `pdb_00008ya0_V_+` from evaluation,
leaving 516 validation examples; do not silently replace the 518-example primary result.
This disclosure does not modify canonical JSONL indices, numerical payloads or training-augmentation lineage.
The final crosscomponent split/lineage report records the exact IDs and independent checks.
