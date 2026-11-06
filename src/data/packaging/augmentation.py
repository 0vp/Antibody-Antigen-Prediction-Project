"""Independent integrity and parent-reference audit for production chi1 variants."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from data.packaging.reader import ReleaseReader
from data.packaging.validation import (
    assert_audit_pin,
    file_hash,
    jsonl,
    validate_inventory,
    validate_references,
)
from data.paths import data_root

INDEX = "manifests/augmentations.jsonl"
PARENT_INDEX = "manifests/examples.jsonl"
TRAIN_IDS = "sabdab2/splits/train.txt"
INVENTORY = "manifests/augmentation-shards.json"
GENERATION = "reports/augmentation-generation.json"
SCIENTIFIC = "reports/augmentation-scientific-audit.json"
PACKAGING = "reports/augmentation-packaging-audit.json"
PREFIX = "sabdab2/augmentations/sidechain-chi1-v1/"


def validate_gates(release: Path) -> dict:
    """Require independent physical/split/contact QC bound to exact production inputs."""
    scientific = json.loads((release / SCIENTIFIC).read_text())
    generation = json.loads((release / GENERATION).read_text())
    if scientific.get("status") not in ("pass", "passed"):
        raise ValueError("Independent augmentation scientific audit has not passed")
    for key, relative in (
        ("augmentation_manifest_sha256", INDEX),
        ("parent_manifest_sha256", PARENT_INDEX),
        ("training_ids_sha256", TRAIN_IDS),
    ):
        if scientific.get(key) != file_hash(release / relative):
            raise ValueError(f"Augmentation scientific audit is stale for {relative}")
    fingerprint = generation.get("fingerprint")
    if not fingerprint or scientific.get("generation_fingerprint") != fingerprint:
        raise ValueError("Augmentation scientific audit has a different generation fingerprint")
    pins = scientific.get("artifact_sha256", {})
    if not {INVENTORY, GENERATION}.issubset(pins):
        raise ValueError(
            "Scientific audit must pin production shard inventory and generation report"
        )
    for relative, expected in pins.items():
        assert_audit_pin(release, relative, expected)
    return scientific


def validate_packaging_gate(release: Path) -> dict:
    validate_gates(release)
    report = json.loads((release / PACKAGING).read_text())
    if report.get("status") != "passed":
        raise ValueError("Independent augmentation packaging audit has not passed")
    for relative, expected in report["inputs"].items():
        assert_audit_pin(release, relative, expected)
    return report


def check_pose_keys(value):
    forbidden = {
        "native_center",
        "native_centroid",
        "source_centroid",
        "original_centroid",
        "relative_translation",
        "native_positions",
        "environment_positions",
    }
    if isinstance(value, dict):
        if forbidden & set(value):
            raise ValueError(
                "Native-pose coordinate provenance must not enter the public augmentation"
            )
        for child in value.values():
            check_pose_keys(child)
    elif isinstance(value, list):
        for child in value:
            check_pose_keys(child)


def audit(release: Path, write: bool = False) -> dict:
    scientific = validate_gates(release)
    generation = json.loads((release / GENERATION).read_text())
    own = json.loads((release / INVENTORY).read_text())
    canonical = json.loads((release / "manifests/sabdab2-shards.json").read_text())
    if any(
        not item["path"].startswith(PREFIX) or not item["path"].endswith(".tar") for item in own
    ):
        raise ValueError("Nonproduction/smoke artifact in augmentation inventory")
    validate_inventory(release, own)
    validate_inventory(release, canonical)
    allowed = {item["path"] for item in own + canonical}
    summary = validate_references(release, INDEX, allowed, "augmentation")
    parents = {row["example_id"]: row for row in jsonl(release / PARENT_INDEX)}
    train = set((release / TRAIN_IDS).read_text().splitlines())
    seen = set()
    roles = Counter()
    parent_roles = set()
    excluded = Counter()
    accepted_parents = set()
    changed_atoms = 0
    changed_residues = 0
    static = (
        "atomic_numbers",
        "atom_names",
        "atom_to_residue",
        "formal_charge",
        "aromatic",
        "experimental_b_factor",
        "occupancy",
        "heavy_complete",
        "backbone_complete",
        "polymer_break_pairs",
    )
    with ReleaseReader(release) as reader:
        for row in jsonl(release / INDEX):
            identifier = row["example_id"]
            parent_id = row["parent_id"]
            parent = parents[parent_id]
            role = row["variant_role"]
            if identifier in seen or (parent_id, role) in parent_roles:
                raise ValueError("Duplicate augmentation identity or duplicate parent/role")
            seen.add(identifier)
            parent_roles.add((parent_id, role))
            if (
                row["split"] != "train"
                or parent["split"] != "train"
                or parent_id not in train
                or row["source_kind"] != "augmented"
                or row["augmentation_method"] != "sidechain-chi1-v1"
                or role not in ("antibody", "antigen")
            ):
                raise ValueError(f"Invalid training-only variant lineage: {identifier}")
            if row.get("status") == "excluded":
                if not row.get("reason") or row.get("artifacts"):
                    raise ValueError("Excluded variant has artifacts or lacks an exclusion reason")
                excluded[row["reason"]] += 1
                continue
            if row.get("status") != "complete":
                raise ValueError("Unfinished production variant")
            if row.get("embedding_parent_id") != parent_id:
                raise ValueError("Accepted variant must inherit its canonical sequence embeddings")
            accepted_parents.add(parent_id)
            if (
                not 1 <= row["attempts"] <= 24
                or row["changed_atoms"] <= 0
                or row["changed_residues"] <= 0
            ):
                raise ValueError(
                    "Variant has no actual heavy-atom change or exceeded bounded attempts"
                )
            int(row["seed_hex"], 16)
            artifacts = row["artifacts"]
            if set(artifacts) != set(parent["artifacts"]) | {"augmentation_provenance"}:
                raise ValueError("Augmentation must preserve canonical artifact interface")
            changed = {role, role + "_metadata", "augmentation_provenance"}
            for key, reference in artifacts.items():
                if key in changed:
                    if not reference["shard"].startswith(PREFIX):
                        raise ValueError(
                            "Changed artifacts must be in the production augmentation view"
                        )
                elif reference != parent["artifacts"][key]:
                    raise ValueError(
                        "Labels/CDR/unchanged partner must reuse exact canonical references"
                    )
            graph = reader.read_artifact(artifacts[role])
            original = reader.read_artifact(parent["artifacts"][role])
            metadata = reader.read_artifact(artifacts[role + "_metadata"])
            original_metadata = reader.read_artifact(parent["artifacts"][role + "_metadata"])
            provenance = reader.read_artifact(artifacts["augmentation_provenance"])
            if graph["positions"].shape != original["positions"].shape or np.array_equal(
                graph["positions"], original["positions"]
            ):
                raise ValueError(
                    "Variant graph shape changed or coordinates are identical to parent"
                )
            for key in static:
                if not np.array_equal(graph[key], original[key]):
                    raise ValueError(f"Immutable atom/residue feature changed: {key}")
            if (
                metadata["residues"] != original_metadata["residues"]
                or metadata["chains"] != original_metadata["chains"]
            ):
                raise ValueError("Variant broke residue/full-sequence correspondence")
            if metadata.get("source_kind") != "augmented":
                raise ValueError("Changed mapping must declare its augmented source kind")
            check_pose_keys(metadata)
            check_pose_keys(provenance)
            roles[role] += 1
            changed_atoms += row["changed_atoms"]
            changed_residues += row["changed_residues"]
    columns = [
        "example_id",
        "parent_id",
        "split",
        "source_kind",
        "augmentation_method",
        "variant_role",
        "seed_hex",
        "attempts",
        "changed_atoms",
        "changed_residues",
        "artifacts",
    ]
    expected_parents = {
        identifier for identifier, row in parents.items() if row["split"] == "train"
    }
    expected_pairs = {
        (identifier, role) for identifier in expected_parents for role in ("antibody", "antigen")
    }
    if parent_roles != expected_pairs or len(seen) != generation["target_views"]:
        raise ValueError(
            "Production augmentation does not account for every requested training parent/role"
        )
    if (
        summary["records"] != generation["accepted_views"]
        or sum(excluded.values()) != generation["excluded_views"]
    ):
        raise ValueError("Augmentation generation counts disagree with complete/excluded records")
    records = iter(row for row in jsonl(release / INDEX) if row["status"] == "complete")
    for batch in pq.ParquetFile(release / "manifests/augmentations.parquet").iter_batches(
        batch_size=1000, columns=columns
    ):
        for row in batch.to_pylist():
            expected = next(records, None)
            row["artifacts"] = {
                key: value for key, value in row["artifacts"].items() if value is not None
            }
            if expected is None or any(row[key] != expected[key] for key in columns):
                raise ValueError("Augmentation Parquet differs from authoritative JSONL")
    if next(records, None) is not None:
        raise ValueError("Augmentation Parquet is missing records")
    report = {
        "status": "passed",
        "scope": "independent artifact integrity and training-only parent-reference audit",
        "records": summary["records"],
        "parents": len(accepted_parents),
        "attempted_views": len(seen),
        "excluded_views": sum(excluded.values()),
        "exclusion_reasons": dict(excluded),
        "variant_roles": dict(roles),
        "changed_atoms": changed_atoms,
        "changed_residues": changed_residues,
        "generation_fingerprint": scientific["generation_fingerprint"],
        "inputs": {
            relative: file_hash(release / relative)
            for relative in (
                INDEX,
                PARENT_INDEX,
                TRAIN_IDS,
                INVENTORY,
                GENERATION,
                SCIENTIFIC,
                "manifests/augmentations.parquet",
                "manifests/sabdab2-shards.json",
            )
        },
        "checks": [
            "all_production_shard_sha256",
            "all_new_payload_sha256_and_nonpickle_decode",
            "canonical_parent_reference_reuse",
            "training_only_unique_parent_role",
            "atom_residue_sequence_identity",
            "no_native_pose_centers",
            "parquet_jsonl_parity",
        ],
        "limitations": [
            "Physical clash and exact native-complex contact checks are certified separately "
            "by the independent scientific audit."
        ],
    }
    if write:
        (release / PACKAGING).write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = data_root(args.data_root)
    print(json.dumps(audit(root / "releases" / args.release_id, args.write), indent=2))


if __name__ == "__main__":
    main()
