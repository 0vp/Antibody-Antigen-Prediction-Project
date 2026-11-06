"""Recover exact-case archive members for case-insensitive filesystem safety.

The original release contains filenames differing only by antibody chain-ID case.
ExFAT and default macOS filesystems cannot preserve both under their native names.
Resolved sources use lowercase SHA-256 storage keys; logical IDs remain case sensitive.
"""

import argparse
import csv
import hashlib
import json
import tarfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from data.download import MD5
from data.paths import data_root


def storage_directory(raw: Path) -> Path:
    """Return the sidecar source directory beside the immutable acquired archive."""
    return raw.parent.parent / "case-safe-structures"


@lru_cache(maxsize=4)
def source_collisions(raw: Path) -> frozenset[str]:
    """Find logical IDs whose source filenames collide after case folding."""
    folded = defaultdict(set)
    with (raw / "abag_split.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            folded[row["INSTANCE"].casefold()].add(row["INSTANCE"])
    return frozenset(
        identifier for group in folded.values() if len(group) > 1 for identifier in group
    )


def source_file(raw: Path, instance: str) -> Path:
    """Resolve a verified override, rejecting ambiguous unrecovered native filenames."""
    digest = hashlib.sha256(instance.encode()).hexdigest()
    override = storage_directory(raw) / f"{digest}.cif"
    if override.is_file():
        return override
    if instance in source_collisions(raw):
        raise ValueError(f"Case-colliding source requires archive recovery: {instance}")
    return raw / f"{instance}.cif"


def recover_sources(root: Path) -> dict:
    """Verify every source structure against the archive and recover unsafe paths.

    The archive's publisher MD5 is verified during the same sequential read used for
    recovery. Recovered files are published atomically only after that check passes.
    Native extracted files are never overwritten. Every logical instance is inventoried.
    """
    release = root / "raw/sabdab2/0.2.0"
    raw = release / "extracted/splits_final"
    archive = release / "splits.tar.gz"
    destination = storage_directory(raw)
    destination.mkdir(parents=True, exist_ok=True)
    collisions = source_collisions(raw)
    with (raw / "abag_split.csv").open(newline="") as stream:
        expected = {row["INSTANCE"] for row in csv.DictReader(stream)}
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    pending = []
    records = []
    seen = set()

    class DigestReader:
        def __init__(self, stream):
            self.stream = stream

        def read(self, size=-1):
            chunk = self.stream.read(size)
            md5.update(chunk)
            sha256.update(chunk)
            return chunk

    with archive.open("rb") as source:
        reader = DigestReader(source)
        with tarfile.open(fileobj=reader, mode="r|gz") as members:
            for member in members:
                name = Path(member.name).name
                if not member.isfile() or not name.endswith(".cif") or name.startswith("._"):
                    continue
                instance = name[:-4]
                if instance not in expected:
                    continue
                if instance in seen:
                    raise ValueError(f"Duplicate exact archive structure name: {member.name}")
                seen.add(instance)
                stream = members.extractfile(member)
                if stream is None:
                    raise ValueError(f"Cannot read archive member {member.name}")
                data = stream.read()
                digest = hashlib.sha256(data).hexdigest()
                native = raw / name
                if native.is_file():
                    with native.open("rb") as current:
                        native_digest = hashlib.file_digest(current, "sha256").hexdigest()
                else:
                    native_digest = None
                reason = (
                    "casefold_collision"
                    if instance in collisions
                    else "native_hash_mismatch"
                    if native_digest != digest
                    else None
                )
                if reason:
                    storage_key = hashlib.sha256(instance.encode()).hexdigest()
                    target = destination / f"{storage_key}.cif"
                    temporary = destination / f"{storage_key}.partial"
                    temporary.write_bytes(data)
                    pending.append((temporary, target))
                else:
                    target = native
                records.append(
                    {
                        "example_id": instance,
                        "archive_member": member.name,
                        "source_sha256": digest,
                        "native_sha256": native_digest,
                        "override_reason": reason,
                        "source_path": target.relative_to(release).as_posix(),
                        "size_bytes": len(data),
                    }
                )
                if len(records) % 1000 == 0:
                    print(f"Verified {len(records)} archive structures", flush=True)
        # Stream mode can stop at the tar end marker before the compressed file ends.
        while reader.read(1024 * 1024):
            pass
    if md5.hexdigest() != MD5:
        raise ValueError(
            "Source archive differs from the publisher checksum; overrides not published"
        )
    if seen != expected:
        raise ValueError(f"Archive identity mismatch; missing={sorted(expected - seen)[:10]}")
    for temporary, target in pending:
        temporary.replace(target)
    report = {
        "archive_md5": md5.hexdigest(),
        "archive_sha256": sha256.hexdigest(),
        "structures_verified": len(records),
        "case_collision_ids": sorted(collisions),
        "override_count": len(pending),
        "other_corrupt_or_missing_ids": [
            row["example_id"] for row in records if row["override_reason"] == "native_hash_mismatch"
        ],
        "policy": (
            "exact archive member recovery; hash-keyed overrides; immutable native extraction"
        ),
    }
    (destination / "source-verification.jsonl").write_text(
        "".join(
            json.dumps(record) + "\n" for record in sorted(records, key=lambda r: r["example_id"])
        )
    )
    (destination / "recovery.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def ensure_case_safe_sources(root: Path) -> dict:
    """Require completed recovery for fresh and previously extracted releases."""
    raw = root / "raw/sabdab2/0.2.0/extracted/splits_final"
    directory = storage_directory(raw)
    report_path = directory / "recovery.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if report.get("archive_md5") == MD5 and all(
            (directory / f"{hashlib.sha256(identifier.encode()).hexdigest()}.cif").is_file()
            for identifier in report.get("case_collision_ids", [])
        ):
            return report
    return recover_sources(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    args = parser.parse_args()
    recover_sources(data_root(args.data_root))


if __name__ == "__main__":
    main()
