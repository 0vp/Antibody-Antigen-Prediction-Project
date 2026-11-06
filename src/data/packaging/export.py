"""Prepare an explicit allowlisted public export; never upload or mark it ready."""

import argparse
import json
import re
import shutil
import subprocess
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path

import pyarrow.parquet as pq

from data.packaging.augmentation import validate_packaging_gate
from data.packaging.validation import (
    INDEX_PATHS,
    file_hash,
    jsonl,
    safe_path,
    validate_inventory,
    validate_references,
    validate_scientific_report,
)
from data.paths import data_root
from data.preprocessing.structures.chemistry import STANDARD

COMPONENTS = {
    "sabdab2": {
        "inventory": "manifests/sabdab2-shards.json",
        "index": "manifests/examples.jsonl",
        "prefixes": (
            "sabdab2/canonical/graphs/atomic/",
            "sabdab2/canonical/mappings/",
            "sabdab2/canonical/labels/contact_4a/",
            "sabdab2/canonical/features/cdr/",
        ),
        "required": (
            "manifests/examples.jsonl",
            "manifests/examples.parquet",
            "reports/processing-summary.json",
            "reports/atomic-supervised-audit.json",
            "reports/exclusions.jsonl",
            "sabdab2/splits/train.txt",
            "sabdab2/splits/validation.txt",
            "sabdab2/splits/test.txt",
            "sabdab2/splits/allocation.json",
            "reports/source-archive-verification.json",
            "reports/split-audit.json",
            "provenance/sources/sabdab2-source-verification.jsonl",
        ),
    },
    "pdb_redo": {
        "inventory": "manifests/pdbredo-shards.json",
        "index": "manifests/pdb_redo.jsonl",
        "prefixes": ("pdb_redo/canonical/graphs/atomic/",),
        "required": (
            "manifests/pdb_redo.jsonl",
            "manifests/pdb_redo.parquet",
            "reports/pdbredo-processing.json",
            "reports/pdbredo-exclusion-review.json",
            "reports/atomic-pdbredo-audit.json",
            "reports/atomic-pdbredo-integrity.json",
            "reports/pdbredo-index-packaging.json",
            "reports/pdbredo-index-audit.json",
            "reports/pdbredo-decontamination-audit.json",
            "pdb_redo/splits/eligible-chains.jsonl",
            "pdb_redo/splits/excluded-chains.jsonl",
            "pdb_redo/splits/chain-index.jsonl",
            "pdb_redo/splits/decontamination.json",
            "pdb_redo/splits/chain-index-run.json",
            "provenance/pdbredo-graph-run.json",
            "pdb_redo/splits/cpu-reference/freeze.json",
            "pdb_redo/splits/cpu-reference/audit.json",
            "pdb_redo/splits/cpu-reference/decontamination.json",
            "pdb_redo/splits/cpu-reference/heldout-homology-cov1.tsv",
            "pdb_redo/splits/cpu-reference/heldout-homology-cov2.tsv",
            "pdb_redo/splits/cpu-reference/train-vs-heldout.tsv",
            "pdb_redo/splits/cpu-reference/validation-vs-test.tsv",
            "provenance/gpu-screen/supervised-cov1.tsv",
            "provenance/gpu-screen/supervised-cov2.tsv",
            "provenance/gpu-screen/supervised-provenance.json",
            "provenance/pdbredo-source-hashes.jsonl",
            "reports/pdbredo-scientific-audit.json",
            "reports/final-split-lineage-audit.json",
        ),
    },
    "embeddings": {
        "inventory": "manifests/embedding-shards.json",
        "index": "shared/embeddings/index.jsonl",
        "prefixes": ("shared/embeddings/esm2-650m/",),
        "required": (
            "shared/embeddings/index.jsonl",
            "shared/embeddings/index.parquet",
            "shared/embeddings/sequences.jsonl",
            "shared/embeddings/sequence_links.jsonl",
            "shared/embeddings/esm2-650m/model.json",
            "reports/embedding-validation.json",
            "provenance/embedding-environment.txt",
        ),
    },
    "augmentation": {
        "inventory": "manifests/augmentation-shards.json",
        "index": "manifests/augmentations.jsonl",
        "prefixes": ("sabdab2/augmentations/sidechain-chi1-v1/",),
        "required": (
            "manifests/augmentations.jsonl",
            "manifests/augmentations.parquet",
            "reports/augmentation-generation.json",
            "reports/augmentation-scientific-audit.json",
            "reports/augmentation-packaging-audit.json",
            "reports/augmentation-parquet-fidelity.json",
            "provenance/augmentation-run.json",
        ),
    },
}


def source_provenance(root: Path, components: list[str]) -> dict[str, Path]:
    """Explicit small source allowlist: templates and published historical membership."""
    selected = {}
    if "sabdab2" in components or "pdb_redo" in components:
        directory = root / "raw/chemistry/ccd"
        for name in ["manifest.json", *(f"{name}.cif" for name in STANDARD)]:
            selected[f"provenance/sources/chemistry/ccd/{name}"] = directory / name
    if "pdb_redo" in components:
        directory = root / "raw/pdb_redo/snapshot-2026-11-05/metadata"
        for name in ("pdbredo_clusters.txt", "pdbredo_splits.txt"):
            selected[f"provenance/sources/pdb_redo/{name}"] = directory / name
    for relative, source in selected.items():
        if not source.is_file() or source.stat().st_size > 100 * 1024**2:
            raise ValueError(f"Missing or oversized reproducible source provenance: {relative}")
    return selected


def collect(release: Path, components: list[str]) -> tuple[set[str], dict, dict]:
    if "augmentation" in components and "sabdab2" not in components:
        raise ValueError("Augmentation requires its canonical SAbDab2 dependency")
    selected = set()
    counts = {}
    inventories = {}
    for name in components:
        spec = COMPONENTS[name]
        inventory = json.loads((release / spec["inventory"]).read_text())
        for entry in inventory:
            if not entry["path"].startswith(spec["prefixes"]) or not entry["path"].endswith(".tar"):
                raise ValueError(f"Unexpected {name} shard: {entry['path']}")
        if not inventory:
            raise ValueError(f"No completed {name} shards")
        validate_inventory(release, inventory)
        shard_paths = {entry["path"] for entry in inventory}
        if name == "augmentation":
            canonical = json.loads((release / "manifests/sabdab2-shards.json").read_text())
            shard_paths |= {item["path"] for item in canonical}
            validate_packaging_gate(release)
        counts[name] = validate_references(release, spec["index"], shard_paths, name)
        counts[name]["shard_files"] = len(inventory)
        counts[name]["shard_size_bytes"] = sum(entry["size_bytes"] for entry in inventory)
        selected.update(shard_paths)
        selected.add(spec["inventory"])
        for relative in spec["required"]:
            if not safe_path(release, relative).is_file():
                raise ValueError(f"Required finalized file missing: {relative}")
            selected.add(relative)
        inventories[name] = inventory
    if "sabdab2" in counts:
        summary = json.loads((release / "reports/processing-summary.json").read_text())
        if counts["sabdab2"]["records"] != summary["processed_examples"]:
            raise ValueError("Supervised final summary disagrees with exported index")
        # Read only stable consumer columns; nested source alias metadata can have null-filled
        # Arrow struct fields, while artifact references must agree exactly with the JSONL.
        columns = [
            "example_id",
            "parent_id",
            "split",
            "status",
            "group_id",
            "source_sha256",
            "graph_policy_version",
            "artifacts",
        ]
        records = iter(jsonl(release / "manifests/examples.jsonl"))
        parquet = pq.ParquetFile(release / "manifests/examples.parquet")
        for batch in parquet.iter_batches(batch_size=1000, columns=columns):
            for row in batch.to_pylist():
                record = next(records, None)
                row["artifacts"] = {
                    key: value for key, value in row["artifacts"].items() if value is not None
                }
                if record is None or any(row[key] != record[key] for key in columns):
                    raise ValueError("Supervised Parquet index differs from authoritative JSONL")
        if next(records, None) is not None:
            raise ValueError("Supervised Parquet index is missing records")
        fidelity_report = "reports/sabdab2-parquet-fidelity.json"
        if (release / fidelity_report).is_file():
            fidelity = json.loads((release / fidelity_report).read_text())
            if (
                fidelity.get("status") != "passed"
                or fidelity["source_jsonl_sha256"]
                != file_hash(release / "manifests/examples.jsonl")
                or fidelity["parquet_sha256_after"]
                != file_hash(release / "manifests/examples.parquet")
            ):
                raise ValueError("Canonical Parquet fidelity report is stale")
            selected.add(fidelity_report)
        cdr_report = "reports/cdr-mapping.json"
        if (release / cdr_report).is_file():
            selected.add(cdr_report)
    if "pdb_redo" in counts:
        summary = json.loads((release / "reports/pdbredo-processing.json").read_text())
        if (
            summary.get("status") != "complete"
            or summary["processed_chains"] != counts["pdb_redo"]["records"]
        ):
            raise ValueError("PDB-REDO graph stage is not complete")
        index_report = json.loads((release / "reports/pdbredo-index-packaging.json").read_text())
        if (
            index_report.get("status") != "passed"
            or index_report["inputs"]["manifests/pdb_redo.jsonl"]
            != file_hash(release / "manifests/pdb_redo.jsonl")
            or index_report["parquet"]["sha256"]
            != file_hash(release / "manifests/pdb_redo.parquet")
            or index_report["rows"] != summary["eligible_chains"]
        ):
            raise ValueError("Pretraining Parquet index/report is stale or inconsistent")
    if "embeddings" in counts:
        summary = json.loads((release / "reports/embedding-validation.json").read_text())
        if (
            summary.get("status") != "passed"
            or summary["sequences"] != counts["embeddings"]["records"]
        ):
            raise ValueError("Embedding stage is not complete")
        links_report = "reports/sequence-links.json"
        if (release / links_report).is_file():
            selected.add(links_report)
    return selected, counts, inventories


def dataset_card(metadata: dict) -> str:
    rows = "\n".join(
        f"| `{name}` | {item['records']:,} | `{json.dumps(item['split_counts'], sort_keys=True)}` "
        f"| {item['shard_files']:,} | {item['shard_size_bytes'] / 1024**3:.3f} |"
        for name, item in metadata["counts"].items()
    )
    pretraining = (
        "PDB-REDO supplies independently selectable unlabeled chain graphs for pretraining."
        if "pdb_redo" in metadata["available_components"]
        else "PDB-REDO pretraining graphs are absent from this preview; "
        "they require a separate completed release."
    )
    augmentation_description = (
        "Training-only sidechain-chi1-v1 local structural variants are included. "
        "They apply bounded native-centered chi1 perturbations to complete observed residues, "
        "preserving atoms/mappings and the full observed 4 Å contact matrix. "
        "Independent checks require no new or worse heavy-atom clash proxy beyond the declared "
        "0.02 Å tolerance in the available source environment. Labels/CDR/unchanged partner "
        "references and sequence features are reused; geometry-dependent graph/SASA features "
        "are refreshed for the changed partner. These are robustness views, not MD, AlphaFold "
        "predictions, energy-ranked conformers or a calibrated ensemble. "
        "Only complete rows in manifests/augmentations.jsonl are trainable; excluded rows "
        "document bounded-attempt failures. See generation and both independent audit reports."
        if "augmentation" in metadata["available_components"]
        else "No structural augmentation is included in this release."
    )
    consumption_views = """
Canonical and augmented training records are deliberately separate:

```python
with (root / "manifests/examples.jsonl").open() as stream:
    canonical = list(map(json.loads, stream))
train = [row for row in canonical if row["split"] == "train"]
validation = [row for row in canonical if row["split"] == "validation"]
test = [row for row in canonical if row["split"] == "test"]
```
"""
    if "augmentation" in metadata["available_components"]:
        consumption_views += """
```python
with (root / "manifests/augmentations.jsonl").open() as stream:
    training_views = [row for row in map(json.loads, stream) if row["status"] == "complete"]
with ReleaseReader(root) as reader:
    view = reader.load_example(training_views[0])
```
Join a view to its canonical `parent_id`; reuse the parent's sequence-embedding links.
Sample native/derived training views under a declared policy, and evaluate on canonical
validation/test records only. Parent IDs never move between splits.
"""
    if "pdb_redo" in metadata["available_components"]:
        consumption_views += """
Unlabeled pretraining graphs can be read independently:

```python
with (root / "manifests/pdb_redo.jsonl").open() as stream:
    chain = next(row for row in map(json.loads, stream)
                 if row["status"] == "complete" and row["split"] == "train")
with ReleaseReader(root) as reader:
    graph = reader.read_artifact(chain["artifacts"]["graph"])
```
The separate pretraining validation/test splits are diagnostics; supervised held-out
screening and source-hash guards are documented in the final reports.
The exact selected raw coordinate subset is archived separately on the optional
[raw-source branch](https://huggingface.co/datasets/triad/atomic-epitope-structures/tree/raw-source-snapshot-2026-11-06).
Require that branch's dedicated snapshot marker to say ready and pin its immutable tag
before reuse. It is a reproducibility source subset, not a second set of training examples
or the entire live PDB-REDO databank; it is excluded from the processed download.
"""
    split_limitation = (
        "**Split limitation:** canonical train/validation share two source depositions, "
        "[6ITC](https://www.rcsb.org/structure/6ITC) and "
        "[8YA0](https://www.rcsb.org/structure/8YA0), through distinct antibody/antigen entities. "
        "The C→A complexes are training group 2; V→E complexes are validation group 1092. "
        "Declared sequence groups and actual full-chain sequences remain separated; "
        "canonical validation is therefore **not entirely PDB-deposition-disjoint**. "
        "The official test set has no PDB-ID overlap with train/validation. "
        "For a secondary PDB-disjoint validation sensitivity analysis, omit only "
        "`pdb_00006itc_V_+` and `pdb_00008ya0_V_+` (516 validation examples). "
        "Keep the frozen primary splits unchanged and report both policies explicitly. "
        "See reports/final-split-lineage-audit.json for the final measured proof."
        if "sabdab2" in metadata["available_components"]
        else ""
    )
    license_url = (
        "https://huggingface.co/datasets/triad/atomic-epitope-structures/"
        f"blob/{metadata['release_id']}/LICENSES.md"
    )
    viewer_names = {
        "sabdab2": "sabdab2_index",
        "pdb_redo": "pdb_redo_index",
        "embeddings": "esm2_index",
        "augmentation": "sidechain_chi1_v1_index",
    }
    viewer_lines = ["configs:"]
    default_component = (
        "sabdab2"
        if "sabdab2" in metadata["available_components"]
        else metadata["available_components"][0]
    )
    for component in metadata["available_components"]:
        parquet_path = COMPONENTS[component]["index"].removesuffix(".jsonl") + ".parquet"
        viewer_lines.extend(
            [
                f"- config_name: {viewer_names[component]}",
                "  data_files:",
                "  - split: index",
                f"    path: {parquet_path}",
            ]
        )
        if component == default_component:
            viewer_lines.append("  default: true")
    viewer_yaml = "\n".join(viewer_lines)
    return f"""---
license: other
license_name: source-dependent
license_link: {license_url}
{viewer_yaml}
task_categories:
  - graph-ml
tags:
  - biology
  - antibody
  - epitope-prediction
  - protein-structure
---

# Atomic epitope structural data

Release `{metadata["release_id"]}` has its current publication state in `release.json`.
Treat it as published training data only when that file says `status: ready` and `published: true`.
That marker is uploaded after remote file hashes and representative reads pass.
The counts below describe completed indexed artifacts, not proposed future components.

| Component | Completed records | Split counts | Shards | Shard size (GiB) |
| --- | ---: | --- | ---: | ---: |
{rows}

{split_limitation}

Only the components listed above are provided. SAbDab2 supplies supervised antibody–protein
antigen observations. {pretraining} No achieved
model performance or state-of-the-art result is claimed by this data release.

Logical example and chain IDs are case-sensitive: never lowercase them for joins.
The source archive has 51 casefold filename groups (102 logical IDs). Acquisition verifies
all 15,810 original CIF members and recovers these colliding entries under hashed storage
names; `source_file(raw, instance)` is the required raw-source resolver. Processed storage
directories/TAR member prefixes use hashes while indices preserve exact logical IDs.
The source archive verification report and per-ID provenance accompany the supervised view.

## Download only what you use

The graph payloads are framework-independent files. Optional Hugging Face configurations
expose each Parquet metadata index separately (`sabdab2_index`, `pdb_redo_index`,
`esm2_index`, `sidechain_chi1_v1_index`, when present), with a single HF split named
`index`. Filter each row's actual `split` and `status`; `index` is not a training split.
Graphs remain referenced TAR members rather than rows decoded automatically by HF.
Each JSONL/Parquet index points to named members of roughly 256 MiB uncompressed TAR
shards. NPZ payloads are compressed, numerical and non-pickle; metadata members can use
lossless `.json.gz` compression transparently handled by the reader. All paths are relative to
the dataset root. Download the index, then the unique shard paths referenced by your
chosen records/components; verify SHA-256 using `manifests/export-files.json`.
Run download scripts with `uv run --with huggingface_hub python your_script.py`.

```python
import json
import os
from data.packaging.reader import ReleaseReader
from data.paths import data_root

storage = data_root()  # set PROJECT_DATA_ROOT to an existing storage directory first
os.environ.setdefault("HF_HUB_CACHE", str(storage / "cache/huggingface/hub"))
os.environ.setdefault("HF_XET_CACHE", str(storage / "cache/huggingface/xet"))
from huggingface_hub import snapshot_download

root = snapshot_download(
    "triad/atomic-epitope-structures", repo_type="dataset",
    revision="{metadata["release_id"]}",
    local_dir=storage / "downloads/atomic-epitope-structures/{metadata["release_id"]}",
    allow_patterns=["release.json", "manifests/examples.jsonl",
                    "manifests/sabdab2-shards.json", "manifests/export-files.json",
                    "sabdab2/splits/*",
                    "sabdab2/canonical/graphs/atomic/train-*.tar",
                    "sabdab2/canonical/mappings/train-*.tar",
                    "sabdab2/canonical/labels/contact_4a/train-*.tar"],
)
with open(f"{{root}}/release.json") as stream:
    release = json.load(stream)
assert release["status"] == "ready" and release["published"]
with open(f"{{root}}/manifests/examples.jsonl") as stream:
    record = next(item for item in map(json.loads, stream) if item["split"] == "train")
with ReleaseReader(root) as reader:  # one reader per worker; bounded open-shard cache
    example = reader.load_example(record, include_labels=True)
    # antibody and antigen are separate inputs; labels are supervision.
```

Install the accompanying repository with `uv sync --locked`. An exact source snapshot,
`pyproject.toml`, `uv.lock` and reader also appear under `provenance/code/`; add its `src/`
to `PYTHONPATH` when using that snapshot. `ReleaseReader.read_artifact(reference)` reads
an individual graph, metadata, CDR or embedding artifact without loading other components.
Use each index's `artifacts` (graphs) or `artifact` (embedding) references. A direct read
checks the member checksum; the export inventory also checks whole-file SHA-256.

{consumption_views}

## Available and absent features

Canonical graphs retain observed heavy atoms, template/explicit-link covalent edges,
separate same-partner spatial edges, sequence correspondence and completeness masks.
SAbDab2 labels are observed heavy-atom contacts at ≤4 Å, computed in the source complex
before independent partner centering/rotation. There are no intermolecular input edges.
Do not feed metadata `input_rotation` to a model; the default loader removes it.

Cached ESM2 t33 650M features, when listed above, are a frozen baseline for both partners.
They are not a verified reproduction of the original SurfBind checkpoint. The proposed
CS224W NOC-Lab/AbCDR-ESM2 paired-antibody extension is **absent** and must be a separately
named optional component if generated. Sequence features are reusable per full-sequence
hash; they do not create additional labeled examples. Join resolved residues using the
documented chain hash and zero-based `sequence_index`; never join by NPZ row order alone.

No mesh/surface point clouds, atom-to-surface correspondence, AlphaFold predictions,
repaired structures or relaxed structures are included.
{augmentation_description}
Atom/residue SASA and `surface_mask` are accessibility annotations, **not surface geometry**.
Generate future surface coordinates from the exported partner frame, or explicitly save
and apply the same transform; separately generated raw-CIF surfaces are not aligned.
Derived data must retain parent IDs, masks, label semantics and the parent's frozen split.

## Supervision and comparisons

Read [SCHEMA.md](SCHEMA.md) before training: contact-pair axes, strict-label limitations,
missing residues, graph feature vocabularies and batching offsets are explicit there.
Some strict masks contain positives only; they cannot by themselves support a meaningful
negative-class benchmark. Predeclare a common evaluation mask, split and label policy for
all ablations. Residue epitope AUPRC is the project primary metric; model experiments must
also report F1/MCC and contact AUPRC where applicable. Retained zero-contact examples are
included in pooled residue metrics; zero observed contacts is not proof of nonbinding.
For per-example AP/MCC, declare how undefined or one-class cases are handled and report
coverage instead of silently dropping them. Do not crop inputs using labels or recover
the bound relative pose.

[PROCESSING.md](PROCESSING.md) describes the implemented pipeline and reproduction commands.
`reports/` holds measured exclusions and validation; `provenance/` records code and source
provenance. When a PDB-REDO component is provided, consult its decontamination report:
historical pretraining membership is screened against held-out supervised structures/homologs.
Unlabeled data are not automatically leakage-free; screening cannot exclude all remote
structural homology.

## Sources and terms

SAbDab2 v0.2.0: DOI [10.5281/zenodo.22019991](https://zenodo.org/records/22019991),
CC BY 4.0. PDB-REDO: dated current-coordinate mirror with historical RDE chain membership,
not an immutable upstream snapshot. ESM2: `facebook/esm2_t33_650M_UR50D`; its exact pinned
revision and windowing configuration are in `shared/embeddings/esm2-650m/model.json`.
See [LICENSES.md](LICENSES.md) for source-specific attribution and limitations.
Raw source mirrors, model weights, intermediate examples, scratch alignments and transfer
archives are intentionally excluded. Public hosting remains subject to the host's storage
policy; this export is not a claim of unlimited free storage.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument(
        "--release-id", default="v0.1.0-draft", help="Live source build under releases/"
    )
    parser.add_argument(
        "--export-id", help="Independent frozen export ID; defaults to source release ID"
    )
    parser.add_argument("--components", nargs="+", choices=COMPONENTS, default=list(COMPONENTS))
    parser.add_argument(
        "--include-report", action="append", default=[], metavar="reports/NAME.json"
    )
    parser.add_argument("--source-file", action="append", default=[], metavar="SOURCE=PUBLIC_NAME")
    parser.add_argument(
        "--normalize-data-root",
        action="append",
        default=[],
        help="Historical data root to normalize in human metadata only",
    )
    parser.add_argument(
        "--write", action="store_true", help="Materialize export; default is preflight"
    )
    args = parser.parse_args()
    if len(args.components) != len(set(args.components)):
        raise ValueError("Select each component only once")
    root = data_root(args.data_root)
    export_id = args.export_id or args.release_id
    if any(
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value)
        for value in (args.release_id, export_id)
    ):
        raise ValueError("Unsafe release ID")
    release = root / "releases" / args.release_id
    destination = root / "exports" / export_id
    repository = Path(__file__).resolve().parents[3]
    normalize_roots = [str(root), *args.normalize_data_root]
    selected, counts, _ = collect(release, args.components)
    validate_scientific_report(release, counts)
    selected.add("reports/atomic-validation.json")
    for relative in args.include_report:
        if not relative.startswith("reports/") or Path(relative).suffix not in (".json", ".jsonl"):
            raise ValueError("Additional report must be an explicit JSON/JSONL path under reports/")
        if safe_path(release, relative).stat().st_size > 100 * 1024**2:
            raise ValueError(
                "Additional reports must be small; publish large diagnostics separately"
            )
        selected.add(relative)
    external = source_provenance(root, args.components)
    if "sabdab2" in args.components and (release / "reports/graph-policy-adoption.json").is_file():
        selected.add("reports/graph-policy-adoption.json")
        for name in ("disulfide-candidate-ambiguity", "explicit-sg-candidate-audit"):
            source = release / f"reports/{name}.json"
            if not source.is_file():
                raise ValueError("Legacy graph-policy adoption is missing its exhaustive proof")
            external[f"provenance/sources/audits/{name}-before-policy2.json"] = source
    for value in args.source_file:
        source, public_name = value.split("=", 1)
        path = Path(source).expanduser().resolve()
        if not path.is_file() or not (path.is_relative_to(root) or path.is_relative_to(repository)):
            raise ValueError(
                "Source provenance must be a local file in the data root or repository"
            )
        relative = f"provenance/sources/{public_name}"
        safe_path(destination, relative)
        if path.stat().st_size > 100 * 1024**2 or relative in external:
            raise ValueError("Duplicate or oversized source provenance file")
        external[relative] = path
    source_inputs = {}
    if "sabdab2" in args.components:
        source_inputs["sabdab2"] = {
            "version": "0.2.0",
            "doi": "10.5281/zenodo.22019991",
            "abag_split_sha256": file_hash(
                root / "raw/sabdab2/0.2.0/extracted/splits_final/abag_split.csv"
            ),
            "coordinate_provenance": "provenance/sources/sabdab2-source-verification.jsonl",
        }
    if "pdb_redo" in args.components:
        snapshots = {
            row["coordinate_snapshot"]
            for row in jsonl(release / "manifests/pdb_redo.jsonl")
            if row["status"] == "complete"
        }
        if len(snapshots) != 1:
            raise ValueError("Expected one explicitly identified coordinate snapshot")
        coordinate_snapshot = snapshots.pop()
        acquisition = root / "raw/pdb_redo" / coordinate_snapshot / "acquisition.json"
        if not acquisition.is_file():
            raise ValueError("Actual coordinate acquisition provenance is missing")
        external["provenance/sources/pdb_redo/acquisition.json"] = acquisition
        source_inputs["pdb_redo"] = {
            "coordinate_snapshot": coordinate_snapshot,
            "frozen_eligibility_reference": (
                "Nov5 coordinate/index reference plus hybrid homology screening"
            ),
            "source": "https://pdb-redo.eu/download",
            "processed_membership": "historical RDE chains reconciled with current coordinates",
            "coordinate_hashes": "source_sha256 in each chain metadata artifact",
        }
    metadata = {
        "release_id": export_id,
        "source_build_id": args.release_id,
        "layout_version": 1,
        "schema_version": 1,
        "status": "prepared",
        "published": False,
        "intended_visibility": "public",
        "available_components": args.components,
        "counts": counts,
        "prepared_at": datetime.now(UTC).isoformat(),
        "excluded_components": [
            "surface_geometry",
            "alphafold",
            "repairs",
            "relaxations",
            "molecular_dynamics_ensembles",
            "abcdr_esm2",
        ],
    }
    print(
        json.dumps(
            {
                "destination": str(destination),
                "counts": counts,
                "allowlisted_source_files": len(selected),
                "write": args.write,
            },
            indent=2,
        )
    )
    if not args.write:
        return
    if destination.exists():
        raise ValueError(
            "Export already exists; inspect it and choose a fresh release/export directory"
        )
    required_bytes = sum(safe_path(release, relative).stat().st_size for relative in selected)
    if shutil.disk_usage(root).free < required_bytes * 1.02:
        raise ValueError("Insufficient external storage for an independent frozen export")
    final_destination = destination
    destination = destination.with_suffix(destination.suffix + ".partial")
    if destination.exists():
        raise ValueError("An interrupted export exists; inspect it before retrying")
    destination.mkdir(parents=True)
    metadata_copies = []
    for relative in sorted(selected):
        source = safe_path(release, relative)
        target = safe_path(destination, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix in (".json", ".jsonl", ".txt"):
            text = source.read_text()
            if relative in INDEX_PATHS.values():
                if any(value in text for value in [*normalize_roots, str(repository)]):
                    raise ValueError(f"Authoritative index is not portable: {relative}")
            else:
                for previous_root in sorted(set(normalize_roots), key=len, reverse=True):
                    text = text.replace(previous_root, "${PROJECT_DATA_ROOT}")
                text = text.replace(str(repository), "${PROJECT_REPOSITORY}")
            target.write_text(text)
        else:
            shutil.copy2(source, target)
        if source.suffix != ".tar":
            metadata_copies.append(
                {
                    "path": relative,
                    "original_sha256": file_hash(source),
                    "exported_sha256": file_hash(target),
                }
            )
    provenance = []
    for relative, source in external.items():
        target = safe_path(destination, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        source_text = source.read_text()
        for previous_root in sorted(set(normalize_roots), key=len, reverse=True):
            source_text = source_text.replace(previous_root, "${PROJECT_DATA_ROOT}")
        target.write_text(source_text)
        provenance.append(
            {
                "path": relative,
                "original_sha256": file_hash(source),
                "path_substitution": "PROJECT_DATA_ROOT",
            }
        )
    code = destination / "provenance/code"
    for package in ("data", "graphs"):
        for source in sorted((repository / "src" / package).rglob("*.py")):
            target = code / source.relative_to(repository)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    # Preserve the package markers referenced by the pinned project build configuration.
    for package in ("models", "training", "evaluation"):
        source = repository / "src" / package / "__init__.py"
        if source.is_file():
            target = code / source.relative_to(repository)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for source in (Path(__file__).parent / "templates").glob("*.md"):
        target = code / "src/data/packaging/templates" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for name in ("pyproject.toml", "uv.lock", ".python-version"):
        # The public filename avoids hidden-files filtering while preserving the selected runtime.
        target_name = "python-version.txt" if name.startswith(".") else name
        shutil.copy2(repository / name, code / target_name)
    commit = None
    dirty = None
    if shutil.which("git"):
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            commit = result.stdout.strip()
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repository,
                check=False,
                capture_output=True,
                text=True,
            )
            dirty = bool(result.stdout.splitlines()) if result.returncode == 0 else None
    (destination / "provenance/export.json").write_text(
        json.dumps(
            {
                "git_head": commit,
                "working_tree_modified": dirty,
                "git_metadata_available": commit is not None,
                "code_snapshot_is_authoritative": True,
                "path_substitutions": ["PROJECT_DATA_ROOT", "PROJECT_REPOSITORY"],
                "source_files": provenance,
                "metadata_copies": metadata_copies,
                "source_inputs": source_inputs,
                "command": [
                    "uv",
                    "run",
                    "python",
                    "-m",
                    "data.packaging.export",
                    "--release-id",
                    args.release_id,
                    "--export-id",
                    export_id,
                    "--components",
                    *args.components,
                    "--write",
                ],
            },
            indent=2,
        )
        + "\n"
    )
    templates = files("data.packaging") / "templates"
    for name in ("SCHEMA.md", "PROCESSING.md", "LICENSES.md"):
        (destination / name).write_text((templates / name).read_text())
    (destination / "README.md").write_text(dataset_card(metadata))
    (destination / "release.json").write_text(json.dumps(metadata, indent=2) + "\n")
    inventory = [
        {
            "path": p.relative_to(destination).as_posix(),
            "size_bytes": p.stat().st_size,
            "sha256": file_hash(p),
        }
        for p in sorted(destination.rglob("*"))
        if p.is_file()
        and not p.name.startswith("._")
        and p.relative_to(destination).as_posix()
        not in (
            "release.json",
            "reports/publication-verification.json",
            "manifests/export-files.json",
        )
    ]
    (destination / "manifests/export-files.json").write_text(json.dumps(inventory, indent=2) + "\n")
    metadata["immutable_inventory"] = {
        "files": len(inventory),
        "size_bytes": sum(entry["size_bytes"] for entry in inventory),
    }
    (destination / "release.json").write_text(json.dumps(metadata, indent=2) + "\n")
    validate_inventory(destination, inventory)
    validate_scientific_report(destination, counts)
    # Re-check the portable copies against the copied shard references, not the live release.
    for name in args.components:
        spec = COMPONENTS[name]
        shards = json.loads((destination / spec["inventory"]).read_text())
        allowed_shards = {r["path"] for r in shards}
        if name == "augmentation":
            canonical = json.loads((destination / "manifests/sabdab2-shards.json").read_text())
            allowed_shards |= {r["path"] for r in canonical}
            validate_packaging_gate(destination)
        validate_references(destination, spec["index"], allowed_shards, name)
    destination.replace(final_destination)
    print("Prepared export verified locally; no upload or ready marker written.", flush=True)


if __name__ == "__main__":
    main()
