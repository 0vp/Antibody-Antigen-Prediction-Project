"""Independent final PDB-REDO byte integrity and portable-index handoff audit."""

import argparse
import gzip
import hashlib
import json
import random
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq

from data.packaging.reader import ReleaseReader
from data.packaging.validation import file_hash, jsonl, safe_path
from data.paths import data_root
from graphs.schema import ProteinGraph


def audit_shard(task):
    root, inventory, references = task
    path = safe_path(root, inventory["path"])
    if path.stat().st_size != inventory["size_bytes"] or file_hash(path) != inventory["sha256"]:
        raise ValueError(f"Whole-shard integrity failure: {path}")
    seen = set()
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if not member.isfile() or member.name not in references or member.name in seen:
                raise ValueError(f"Unreferenced/duplicate/unsafe TAR entry: {path}:{member.name}")
            payload = archive.extractfile(member).read()
            if hashlib.sha256(payload).hexdigest() != references[member.name]:
                raise ValueError(f"Member integrity failure: {path}:{member.name}")
            if member.name.endswith(".json.gz"):
                json.loads(gzip.decompress(payload))
            elif member.name.endswith(".json"):
                json.loads(payload)
            seen.add(member.name)
    if seen != set(references):
        raise ValueError(f"Missing indexed TAR members: {path}")
    return len(seen), path.stat().st_size


def audit(release, workers=4, sample_size=256):
    processing = json.loads((release / "reports/pdbredo-processing.json").read_text())
    if processing.get("status") != "complete":
        raise ValueError("Producer is not complete")
    index = release / "manifests/pdb_redo.jsonl"
    inventory = json.loads((release / "manifests/pdbredo-shards.json").read_text())
    references = defaultdict(dict)
    counts = Counter()
    samples = []
    rng = random.Random(20261106)
    accepted = 0
    parquet_rows = (
        row
        for batch in pq.ParquetFile(release / "manifests/pdb_redo.parquet").iter_batches(1000)
        for row in batch.to_pylist()
    )
    for record in jsonl(index):
        parquet = next(parquet_rows)
        if any(parquet.get(key) != value for key, value in record.items()):
            raise ValueError(f"Parquet field loss: {record['chain_id']}")
        counts[record["status"]] += 1
        if record["status"] != "complete":
            continue
        accepted += 1
        if len(samples) < sample_size:
            samples.append(record)
        else:
            position = rng.randrange(accepted)
            if position < sample_size:
                samples[position] = record
        for ref in record["artifacts"].values():
            shard = references[ref["shard"]]
            if ref["member"] in shard:
                raise ValueError("Duplicate artifact member reference")
            shard[ref["member"]] = ref["sha256"]
    if next(parquet_rows, None) is not None:
        raise ValueError("Unexpected extra Parquet rows")
    if counts["complete"] != processing["processed_chains"] or (
        counts["excluded"] != processing["excluded_chains"]
    ):
        raise ValueError("Final counts do not match producer report")
    if set(references) != {row["path"] for row in inventory}:
        raise ValueError("Shard inventory/reference mismatch")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        totals = list(
            pool.map(audit_shard, ((release, row, references[row["path"]]) for row in inventory))
        )
    atoms = edges = 0
    with ReleaseReader(release) as reader:
        for record in samples:
            graph = reader.read_artifact(record["artifacts"]["graph"])
            metadata = reader.read_artifact(record["artifacts"]["metadata"])
            ProteinGraph(
                graph["positions"],
                graph["atomic_numbers"],
                graph["edge_index"],
                graph["edge_type"],
                graph["atom_to_residue"],
                tuple(metadata["residues"]),
            ).validate()
            if any(value.dtype.hasobject for value in graph.values()):
                raise ValueError("Unsafe graph object dtype")
            if not all(
                np.isfinite(value).all()
                for value in graph.values()
                if np.issubdtype(value.dtype, np.number)
            ):
                raise ValueError("Nonfinite numeric graph payload")
            if (
                metadata.get("frozen_sequence_id") != record["sequence_id"]
                or not metadata.get("sequence_identity_verified")
                or metadata.get("source_sha256") != record["source_coordinate_sha256"]
                or metadata.get("coordinate_snapshot") != record["coordinate_snapshot"]
            ):
                raise ValueError("Metadata/source identity mismatch")
            for residue_index, residue in enumerate(metadata["residues"]):
                chain = metadata["chains"][residue["chain_id"]]
                if chain["sequence_to_residue"][residue["sequence_index"]] != residue_index:
                    raise ValueError("Broken residue/sequence inverse mapping")
            atoms += len(graph["positions"])
            edges += graph["edge_index"].shape[1]
    inputs = (
        "manifests/pdb_redo.jsonl",
        "manifests/pdb_redo.parquet",
        "manifests/pdbredo-shards.json",
        "reports/pdbredo-processing.json",
        "reports/pdbredo-index-packaging.json",
        "provenance/pdbredo-graph-run.json",
        "pdb_redo/splits/eligible-chains.jsonl",
    )
    report = {
        "status": "passed",
        "scope": "packaging_integrity_not_scientific_geometry_certification",
        "records": accepted,
        "accounted_chains": sum(counts.values()),
        "counts": dict(counts),
        "inputs": {relative: file_hash(release / relative) for relative in inputs},
        "checks": {
            "all_shard_sha256": len(inventory),
            "all_member_sha256": sum(row[0] for row in totals),
            "all_json_metadata_decoded": accepted,
            "bytes_verified": sum(row[1] for row in totals),
            "all_parquet_source_fields_equal": sum(counts.values()),
            "seeded_reader_graph_samples": len(samples),
            "seed": 20261106,
            "sample_atoms": atoms,
            "sample_directed_edges": edges,
        },
        "sample_chain_ids": [row["chain_id"] for row in samples],
        "limitations": [
            "Exhaustive byte/index integrity; graph decoding/mappings sampled.",
            "Independent scientific and split-lineage audits are separate mandatory gates.",
        ],
    }
    (release / "reports/atomic-pdbredo-integrity.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    release = data_root(args.data_root) / "releases" / args.release_id
    print(json.dumps(audit(release, args.workers), indent=2))


if __name__ == "__main__":
    main()
