"""Read-only integrity checks shared by local export and remote publication."""

import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath

from data.packaging.reader import ReleaseReader

INDEX_PATHS = {
    "sabdab2": "manifests/examples.jsonl",
    "pdb_redo": "manifests/pdb_redo.jsonl",
    "embeddings": "shared/embeddings/index.jsonl",
    "augmentation": "manifests/augmentations.jsonl",
}


def safe_path(root: Path, relative: str) -> Path:
    """Reject traversal, hidden sidecars and unfinished files in public inventories."""
    name = PurePosixPath(relative)
    if (
        name.is_absolute()
        or not name.parts
        or any(part in (".", "..") or part.startswith(".") for part in name.parts)
        or name.suffix in (".partial", ".part", ".tmp")
        or "\\" in relative
    ):
        raise ValueError(f"Unsafe public artifact path: {relative}")
    path = root.joinpath(*name.parts)
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Public artifact leaves release: {relative}")
    return path


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl(path: Path):
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Blank JSONL record: {path.name}:{number}")
            yield json.loads(line)


def assert_audit_pin(root: Path, relative: str, expected: str):
    """Verify raw audit inputs, or declared path-only normalization of public metadata."""
    actual = file_hash(safe_path(root, relative))
    if actual == expected:
        return
    provenance = root / "provenance/export.json"
    metadata_path = (
        relative.startswith(("reports/", "provenance/"))
        or relative
        in ("pdb_redo/splits/decontamination.json", "pdb_redo/splits/chain-index-run.json")
        or (relative.startswith("pdb_redo/splits/cpu-reference/") and relative.endswith(".json"))
    )
    if metadata_path and provenance.is_file():
        exported = json.loads(provenance.read_text())
        for copied in exported.get("metadata_copies", []):
            if (
                copied["path"] == relative
                and copied["original_sha256"] == expected
                and copied["exported_sha256"] == actual
            ):
                return
    raise ValueError(f"Audit pin differs: {relative}")


def validate_inventory(root: Path, inventory: list[dict]) -> dict:
    """Hash every allowlisted file, using bounded memory."""
    seen = set()
    total = 0
    for record in inventory:
        relative = record["path"]
        if relative in seen:
            raise ValueError(f"Duplicate inventory path: {relative}")
        seen.add(relative)
        path = safe_path(root, relative)
        if not path.is_file() or path.stat().st_size != record["size_bytes"]:
            raise ValueError(f"Missing or wrong-sized public artifact: {relative}")
        if file_hash(path) != record["sha256"]:
            raise ValueError(f"Public artifact checksum mismatch: {relative}")
        total += record["size_bytes"]
    return {"files": len(seen), "size_bytes": total, "sha256_verified": True}


def validate_scientific_report(root: Path, counts: dict) -> dict:
    """Bind the independent scientific audit to these exact final indices/counts."""
    report = json.loads((root / "reports/atomic-validation.json").read_text())
    if report.get("status") != "passed" or not report.get("checks"):
        raise ValueError("Final independent scientific audit has not passed")
    for component, summary in counts.items():
        index = INDEX_PATHS[component]
        if report.get("manifest_sha256", {}).get(index) != file_hash(root / index):
            raise ValueError(f"Scientific audit is stale or absent for {index}")
        if report.get("component_counts", {}).get(component) != summary["records"]:
            raise ValueError(f"Scientific audit count mismatch for {component}")
    if "augmentation" in counts:
        from data.packaging.augmentation import validate_packaging_gate

        validate_packaging_gate(root)
    if "pdb_redo" in counts:
        pdb = json.loads((root / "reports/atomic-pdbredo-audit.json").read_text())
        if pdb.get("status") != "passed" or pdb["records"] != counts["pdb_redo"]["records"]:
            raise ValueError("Final independent PDB scientific/integrity gate did not pass")
        for relative, expected in pdb["inputs"].items():
            assert_audit_pin(root, relative, expected)
        implementation = root / "provenance/code/src/data/preprocessing/validation/pdb_atomic.py"
        if (
            implementation.is_file()
            and file_hash(implementation) != (pdb["checks"]["scientific_implementation_sha256"])
        ):
            raise ValueError("Exported scientific verifier source does not match its audit")
        cross = json.loads((root / "reports/final-split-lineage-audit.json").read_text())
        if cross.get("status") not in ("pass", "passed"):
            raise ValueError("Final crosscomponent lineage/split audit has not passed")
        for relative, expected in cross["artifact_sha256"].items():
            assert_audit_pin(root, relative, expected)
    return report


def validate_references(root: Path, index: str, shards: set[str], kind: str) -> dict:
    """Check every index reference and load one representative record per split."""
    identifiers = set()
    counts = Counter()
    samples = {}
    for record in jsonl(root / index):
        if record.get("status", "complete") == "excluded":
            continue
        if record.get("status", "complete") != "complete":
            raise ValueError(f"Unfinished {kind} index record")
        identifier = record[
            {"sabdab2": "example_id", "augmentation": "example_id", "pdb_redo": "chain_id"}.get(
                kind, "sequence_id"
            )
        ]
        if identifier in identifiers:
            raise ValueError(f"Duplicate {kind} record: {identifier}")
        identifiers.add(identifier)
        split = record.get("split", "all")
        counts[split] += 1
        refs = record["artifacts"] if kind != "embeddings" else {"embedding": record["artifact"]}
        for reference in refs.values():
            safe_path(root, reference["shard"])
            member = PurePosixPath(reference["member"])
            if member.is_absolute() or ".." in member.parts:
                raise ValueError("Unsafe TAR member reference")
            if reference["shard"] not in shards or len(reference["sha256"]) != 64:
                raise ValueError(f"Uninventoried {kind} reference: {identifier}")
        samples.setdefault(split, record)
    if not identifiers:
        raise ValueError(f"Cannot export empty component: {kind}")
    with ReleaseReader(root) as reader:
        for record in samples.values():
            refs = (
                record["artifacts"] if kind != "embeddings" else {"embedding": record["artifact"]}
            )
            for reference in refs.values():
                reader.read_artifact(reference)
    return {
        "records": len(identifiers),
        "split_counts": dict(counts),
        "sampled_splits": list(samples),
    }
