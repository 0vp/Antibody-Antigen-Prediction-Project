"""Validate a completed pretraining manifest and optionally write bounded Parquet batches."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.packaging.validation import file_hash, jsonl, safe_path
from data.paths import data_root

REFERENCE = pa.struct([(name, pa.string()) for name in ("shard", "member", "sha256")])
SCHEMA = pa.schema(
    [
        ("chain_id", pa.string()),
        ("pdb_id", pa.string()),
        ("author_chain_id", pa.string()),
        ("sequence_id", pa.string()),
        ("source_coordinate_sha256", pa.string()),
        ("coordinate_snapshot", pa.string()),
        ("actual_source_sequence_ids", pa.list_(pa.string())),
        ("length", pa.int64()),
        ("cluster", pa.string()),
        ("source_split", pa.string()),
        ("split", pa.string()),
        ("parent_id", pa.string()),
        ("source_kind", pa.string()),
        ("status", pa.string()),
        ("reason", pa.string()),
        ("graph_policy_version", pa.int16()),
        ("quality_flags", pa.list_(pa.string())),
        ("ambiguous_disulfide_candidates", pa.int64()),
        ("suppressed_disulfide_candidates", pa.int64()),
        ("artifacts", pa.struct([("graph", REFERENCE), ("metadata", REFERENCE)])),
    ],
    metadata={b"schema_name": b"atomic-epitope.pdb-redo-index", b"schema_version": b"1"},
)
SCHEMA_FIELDS = frozenset(SCHEMA.names)


def exclusion_category(reason: str) -> str:
    """Stable small taxonomy; retain the full original reason in the index."""
    for prefix, category in (
        ("Unsupported or microheterogeneous residue", "unsupported_or_microheterogeneous_residue"),
        ("Implausible template bond geometry", "implausible_covalent_geometry"),
        ("Conflicting explicit covalent partners", "conflicting_explicit_covalent_partners"),
        ("Sequence mismatch", "sequence_correspondence"),
        ("Unknown template atom", "unknown_template_atom"),
        ("Duplicate atom names", "duplicate_selected_atom"),
        ("Element/template mismatch", "element_template_mismatch"),
        ("Partner has no supported resolved atoms", "no_supported_resolved_atoms"),
        ("Annotated chain not found", "missing_annotated_chain"),
        ("Non-finite coordinates", "nonfinite_coordinates"),
    ):
        if prefix in reason:
            return category
    return reason.split(":", 1)[0] + ":other"


def validate_record(record: dict, expected: set[str], seen: set[str], shards: set[str]):
    unknown = set(record) - SCHEMA_FIELDS
    if unknown:
        raise ValueError(f"Unversioned pretraining index fields: {sorted(unknown)}")
    identifier = record["chain_id"]
    if identifier not in expected or identifier in seen:
        raise ValueError(f"Unexpected or duplicate pretraining chain: {identifier}")
    seen.add(identifier)
    if record.get("parent_id") != identifier or record.get("source_kind") != "observed":
        raise ValueError(f"Invalid canonical chain lineage: {identifier}")
    if record["split"] not in ("train", "validation", "test"):
        raise ValueError(f"Invalid pretraining split: {identifier}")
    if record["status"] == "excluded":
        if not record.get("reason") or record.get("artifacts"):
            raise ValueError(
                f"Excluded chain has missing reason or unexpected artifacts: {identifier}"
            )
        return
    if record["status"] != "complete" or record.get("graph_policy_version") != 2:
        raise ValueError(f"Unfinished/stale graph record: {identifier}")
    if (
        record.get("actual_source_sequence_ids") != [record["sequence_id"]]
        or len(record.get("source_coordinate_sha256", "")) != 64
        or not record.get("coordinate_snapshot")
    ):
        raise ValueError(f"Missing or mismatched frozen-sequence/source guard: {identifier}")
    if not isinstance(record.get("quality_flags"), list):
        raise ValueError(f"Missing quality flag list: {identifier}")
    artifacts = record["artifacts"]
    if set(artifacts) != {"graph", "metadata"}:
        raise ValueError(f"Invalid graph/metadata references: {identifier}")
    for key, reference in artifacts.items():
        if set(reference) != {"shard", "member", "sha256"}:
            raise ValueError(f"Invalid artifact reference schema: {identifier}")
        relative = reference["shard"]
        member = reference["member"]
        if not relative.startswith("pdb_redo/canonical/graphs/atomic/") or not relative.endswith(
            ".tar"
        ):
            raise ValueError("Unexpected pretraining component or unfinished shard")
        if Path(member).is_absolute() or ".." in Path(member).parts:
            raise ValueError("Unsafe pretraining TAR member")
        if (key == "graph" and not member.endswith(".npz")) or (
            key == "metadata" and not member.endswith((".json", ".json.gz"))
        ):
            raise ValueError("Unexpected pretraining member format")
        if len(reference["sha256"]) != 64:
            raise ValueError("Invalid artifact SHA-256")
        shards.add(relative)


def package_index(release: Path, write: bool = False, batch_size: int = 1000) -> dict:
    """Retain only identifier sets and one record batch, never all decoded records."""
    if not 1 <= batch_size <= 10000:
        raise ValueError("Batch size must be between 1 and 10,000")
    processing = release / "reports/pdbredo-processing.json"
    summary = json.loads(processing.read_text())
    if summary.get("status") != "complete":
        raise ValueError("PDB-REDO graph processing has not completed")
    eligible = release / "pdb_redo/splits/eligible-chains.jsonl"
    graph_run_path = release / "provenance/pdbredo-graph-run.json"
    graph_run = json.loads(graph_run_path.read_text())
    eligible_sha256 = file_hash(eligible)
    if (
        graph_run.get("eligible_sha256") != eligible_sha256
        or graph_run.get("graph_policy_version") != 2
    ):
        raise ValueError("Graph-run provenance is stale or uses a different eligibility/policy")
    expected = set()
    for record in jsonl(eligible):
        identifier = record["chain_id"]
        if identifier in expected:
            raise ValueError(f"Duplicate eligible chain: {identifier}")
        expected.add(identifier)
    if not expected or summary["eligible_chains"] != len(expected):
        raise ValueError("Completed graph summary does not match unique eligible membership")
    if summary["processed_chains"] + summary["excluded_chains"] != len(expected):
        raise ValueError("Graph summary does not account for every eligible chain")
    manifest = release / "manifests/pdb_redo.jsonl"
    original_stat = manifest.stat()
    destination = release / "manifests/pdb_redo.parquet"
    temporary = destination.with_suffix(".parquet.partial")
    writer = pq.ParquetWriter(temporary, SCHEMA, compression="zstd") if write else None
    seen = set()
    shards = set()
    states = Counter()
    splits = Counter()
    flags = Counter()
    exclusions = Counter()
    digest = hashlib.sha256()
    batch = []
    try:
        with manifest.open("rb") as stream:
            for line in stream:
                digest.update(line)
                record = json.loads(line)
                validate_record(record, expected, seen, shards)
                states[record["status"]] += 1
                splits[(record["split"], record["status"])] += 1
                flags.update(record.get("quality_flags") or [])
                if record["status"] == "excluded":
                    exclusions[exclusion_category(record["reason"])] += 1
                batch.append(record)
                if len(batch) == batch_size:
                    table = pa.Table.from_pylist(batch, schema=SCHEMA)
                    if writer is not None:
                        writer.write_table(table, row_group_size=batch_size)
                    batch.clear()
        if batch:
            table = pa.Table.from_pylist(batch, schema=SCHEMA)
            if writer is not None:
                writer.write_table(table, row_group_size=batch_size)
        if seen != expected:
            raise ValueError(
                f"Final pretraining manifest is incomplete: {len(expected - seen)} missing"
            )
        if (
            states["complete"] != summary["processed_chains"]
            or states["excluded"] != summary["excluded_chains"]
        ):
            raise ValueError(
                "Final pretraining status counts disagree with completed graph summary"
            )
        current_stat = manifest.stat()
        if (current_stat.st_ino, current_stat.st_size, current_stat.st_mtime_ns) != (
            original_stat.st_ino,
            original_stat.st_size,
            original_stat.st_mtime_ns,
        ):
            raise ValueError("Pretraining manifest changed during index packaging")
        for relative in shards:
            if not safe_path(release, relative).is_file():
                raise ValueError(f"Manifest references an unclosed/missing graph shard: {relative}")
    finally:
        if writer is not None:
            writer.close()
    report = {
        "status": "passed",
        "index_schema_version": 1,
        "rows": len(seen),
        "counts": {state: states[state] for state in ("complete", "excluded")},
        "split_counts": {
            split: {state: splits[(split, state)] for state in ("complete", "excluded")}
            for split in ("train", "validation", "test")
        },
        "quality_flag_counts": dict(flags),
        "exclusion_categories": dict(exclusions),
        "referenced_shards": len(shards),
        "batch_size": batch_size,
        "inputs": {
            "manifests/pdb_redo.jsonl": digest.hexdigest(),
            "pdb_redo/splits/eligible-chains.jsonl": file_hash(eligible),
            "reports/pdbredo-processing.json": file_hash(processing),
            "provenance/pdbredo-graph-run.json": file_hash(graph_run_path),
        },
        "checks": [
            "exact_unique_eligible_membership",
            "complete_or_excluded_accounting",
            "stable_explicit_arrow_schema",
            "closed_referenced_shards",
        ],
        "limitations": ["This index check does not replace the independent graph/sequence audit."],
    }
    if write:
        metadata = pq.read_metadata(temporary)
        if metadata.num_rows != len(seen) or not metadata.schema.to_arrow_schema().equals(SCHEMA):
            raise ValueError("Written Parquet schema/count verification failed")
        temporary.replace(destination)
        report["parquet"] = {
            "path": "manifests/pdb_redo.parquet",
            "sha256": file_hash(destination),
            "size_bytes": destination.stat().st_size,
        }
        (release / "reports/pdbredo-index-packaging.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument(
        "--write", action="store_true", help="Write Parquet and its final check report"
    )
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = safe_path(root / "releases", args.release_id)
    print(json.dumps(package_index(release, args.write, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
