"""Independently replay every raw-coordinate archive payload against producer hashes."""

import argparse
import hashlib
import json
import subprocess
import tarfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from data.paths import data_root
from data.preprocessing.validation.atomic_supervised import require


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    raw = root / "raw/pdb_redo/snapshot-2026-11-06"
    creator_path = root / "archives/pdb-redo-snapshot-2026-11-06-selected.json"
    creator = json.loads(creator_path.read_text())
    require(creator["status"] == "complete", "Creator has not completed archive verification")
    archive = Path(creator["archive_path"]).resolve()
    require(archive.is_relative_to(root) and archive.is_file(), "Archive path")
    selection = raw / "eligible-coordinate-files.txt"
    acquisition = raw / "acquisition.json"
    inventory_path = release / "provenance/pdbredo-source-hashes.jsonl"
    scientific_path = release / "reports/pdbredo-scientific-audit.json"
    scientific = json.loads(scientific_path.read_text())
    require(scientific["status"] == "passed", "Scientific source inventory not finalized")
    require(
        digest(inventory_path) == scientific["raw_source_inventory_sha256"],
        "Scientific inventory binding",
    )
    selected = selection.read_text().splitlines()
    require(len(selected) == len(set(selected)) == 130008, "Selection cardinality")
    selected_set = set(selected)
    expected = {}
    for line in inventory_path.open():
        row = json.loads(line)
        name = row["path"]
        require(name not in expected, "Duplicate inventory path")
        require(
            len(row["sha256"]) == 64 and all(c in "0123456789abcdef" for c in row["sha256"]),
            "Inventory checksum encoding",
        )
        expected[name] = row["sha256"]
    require(set(expected) == selected_set, "Inventory/selection membership")
    selection_hash = digest(selection)
    acquisition_hash = digest(acquisition)
    require(selection_hash == creator["file_list_sha256"], "Creator selection binding")
    require(acquisition_hash == creator["acquisition_sha256"], "Creator acquisition binding")
    metadata_hashes = {
        "acquisition.json": acquisition_hash,
        "eligible-coordinate-files.txt": selection_hash,
    }
    before = archive.stat()
    archive_hash = digest(archive)
    require(
        archive_hash == creator["archive_sha256"] and before.st_size == creator["archive_bytes"],
        "Independent compressed archive SHA/size",
    )
    seen = set()
    count = metadata_count = coordinate_bytes = total_entries = 0
    command = ["zstd", "-dc", str(archive)]
    log_path = release / "provenance/pdbredo-source-archive-zstd.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|") as contents:
                for member in contents:
                    name = member.name
                    path = PurePosixPath(name)
                    require(
                        not path.is_absolute() and ".." not in path.parts, "Unsafe archive path"
                    )
                    require(member.isfile(), "Non-regular archive member")
                    require(name not in seen, "Duplicate archive member")
                    require(name in expected or name in metadata_hashes, "Unknown archive member")
                    seen.add(name)
                    stream = contents.extractfile(member)
                    require(stream is not None, "Unreadable archive payload")
                    checksum = hashlib.sha256()
                    amount = 0
                    for block in iter(lambda handle=stream: handle.read(4 * 1024**2), b""):
                        checksum.update(block)
                        amount += len(block)
                    stream.close()
                    require(amount == member.size, "Truncated archive payload")
                    require(
                        checksum.hexdigest() == expected.get(name, metadata_hashes.get(name)),
                        "Archive member SHA mismatch: " + name,
                    )
                    total_entries += 1
                    if name in expected:
                        require(amount > 0, "Empty coordinate payload")
                        count += 1
                        coordinate_bytes += amount
                    else:
                        metadata_count += 1
                    if count and count % 10000 == 0:
                        print(count, "raw CIF payload hashes verified", flush=True)
                while block := contents.fileobj.read(1024**2):
                    require(not any(block), "Unexpected nonzero trailing TAR data")
            require(process.wait(timeout=30) == 0, "Zstandard stream validation")
        except Exception:
            process.kill()
            process.wait()
            raise
        finally:
            if process.stdout:
                process.stdout.close()
    require(seen == selected_set | set(metadata_hashes), "Archive member set")
    require(
        count == 130008 and metadata_count == 2 and total_entries == 130010,
        "Archive entry accounting",
    )
    after = archive.stat()
    require(
        (before.st_size, before.st_mtime_ns, before.st_ino)
        == (after.st_size, after.st_mtime_ns, after.st_ino),
        "Archive changed during audit",
    )
    input_paths = [creator_path, acquisition, selection, inventory_path]
    report = {
        "status": "passed",
        "path_base": "PROJECT_DATA_ROOT",
        "checked_at": datetime.now(UTC).isoformat(),
        "audit_implementation_sha256": digest(Path(__file__)),
        "archive": {
            "path": archive.relative_to(root).as_posix(),
            "size_bytes": after.st_size,
            "sha256": archive_hash,
        },
        "source_inventory": {
            "path": inventory_path.relative_to(root).as_posix(),
            "sha256": digest(inventory_path),
            "compression": "none",
            "format": "JSONL",
        },
        "selection_sha256": selection_hash,
        "counts": {
            "coordinate_files": count,
            "provenance_entries": metadata_count,
            "total_regular_entries": total_entries,
            "coordinate_bytes": coordinate_bytes,
            "duplicate_members": 0,
            "unknown_members": 0,
            "hash_mismatches": 0,
        },
        "inputs": {path.relative_to(root).as_posix(): digest(path) for path in input_paths},
        "checks": [
            "independent compressed-file SHA256 and size",
            "complete Zstandard and TAR stream replay",
            "exact selected CIF set, no duplicates or unsafe/non-regular members",
            "SHA256 of every CIF payload equals final producer source inventory",
            "exact acquisition and selection provenance payload hashes",
            "no nonzero trailing TAR payload and no archive mutation during audit",
        ],
        "limitations": [
            "Certifies source preservation; raw biochemical validity is outside this audit.",
            "Raw archive includes source files whose derivative chain graphs were quarantined.",
            "Archive SHA identifies the exact files acquired from a live upstream.",
        ],
    }
    output = release / "reports/pdbredo-source-archive-audit.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
