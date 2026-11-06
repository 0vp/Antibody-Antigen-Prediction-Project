"""Publish moderate-sized tar shards plus a checksum-indexed example manifest."""

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.paths import data_root


class Shards:
    """Append-only component shards; closing a shard atomically publishes its bytes."""

    def __init__(
        self,
        root: Path,
        component: str,
        split: str,
        limit: int = 256 * 1024**2,
        resume: bool = False,
    ):
        self.root = root
        self.component = component
        self.split = split
        self.limit = limit
        self.number = (
            max(
                (int(p.stem.rsplit("-", 1)[1]) for p in (root / component).glob(f"{split}-*.tar")),
                default=-1,
            )
            if resume
            else -1
        )
        self.size = 0
        self.archive = None
        self.inventory = []

    def close(self):
        if self.archive is None:
            return
        self.archive.close()
        self.temporary.replace(self.path)
        self.inventory.append(
            {
                "path": self.path.relative_to(self.root).as_posix(),
                "size_bytes": self.path.stat().st_size,
                "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            }
        )
        self.archive = None

    def add(self, member: str, payload: bytes) -> dict:
        if self.archive is None or (self.size and self.size + len(payload) > self.limit):
            self.close()
            self.number += 1
            self.size = 0
            self.path = self.root / self.component / f"{self.split}-{self.number:04d}.tar"
            # Recheck on every large-file rollover, including long jobs on removable SSDs.
            data_root(str(self.root))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.temporary = self.path.with_suffix(".partial")
            self.archive = tarfile.open(self.temporary, "w")
        info = tarfile.TarInfo(member)
        info.size = len(payload)
        info.mtime = 0
        info.mode = 0o644
        self.archive.addfile(info, io.BytesIO(payload))
        self.size += len(payload)
        return {
            "shard": self.path.relative_to(self.root).as_posix(),
            "member": member,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    build = [json.loads(line) for line in (release / "manifests/sabdab2.jsonl").open()]
    expected_ids = set()
    for split in ("train", "validation", "test"):
        expected_ids.update((release / f"sabdab2/splits/{split}.txt").read_text().splitlines())
    actual_ids = [record["example_id"] for record in build]
    if (
        len(actual_ids) != len(set(actual_ids))
        or set(actual_ids) != expected_ids
        or len(expected_ids) != 6155
    ):
        raise ValueError("Supervised manifest membership is incomplete or duplicated")
    if any(record["status"] not in ("complete", "excluded") for record in build):
        raise ValueError("Unexpected processing state")
    if any(
        record.get("pipeline_version") != 5 for record in build if record["status"] == "complete"
    ):
        raise ValueError("Stale processing version")
    records = []
    writers = {}
    excluded = []
    for item in build:
        if item["status"] != "complete":
            excluded.append(item)
            continue
        split = item["split"]
        identifier = item["example_id"]
        # Example IDs can differ only in case; members must also extract safely on ExFAT.
        storage_key = hashlib.sha256(identifier.encode()).hexdigest()
        directory = release / item["artifact_dir"]
        artifacts = {}
        layout = {
            "antibody": ("graphs/atomic", "antibody.npz"),
            "antigen": ("graphs/atomic", "antigen.npz"),
            "antibody_metadata": ("mappings", "antibody.json"),
            "antigen_metadata": ("mappings", "antigen.json"),
            "labels": ("labels/contact_4a", "labels.npz"),
        }
        if "cdr.npz" in item["files"]:
            layout["cdr"] = ("features/cdr", "cdr.npz")
            layout["cdr_metadata"] = ("features/cdr", "cdr.json")
        for key, (component, name) in layout.items():
            payload = (directory / name).read_bytes()
            if hashlib.sha256(payload).hexdigest() != item["files"][name]:
                raise ValueError("Source artifact checksum mismatch")
            if name.endswith(".json"):
                payload = gzip.compress(payload, compresslevel=1, mtime=0)
                name += ".gz"
            group = f"sabdab2/canonical/{component}"
            writer = writers.setdefault((group, split), Shards(release, group, split))
            artifacts[key] = writer.add(f"{storage_key}/{name}", payload)
        record = {k: v for k, v in item.items() if k not in ["artifact_dir", "files"]}
        record["artifacts"] = artifacts
        records.append(record)
    inventory = []
    for writer in writers.values():
        writer.close()
        inventory.extend(writer.inventory)
    with (release / "manifests/examples.jsonl").open("w") as output:
        for item in records:
            output.write(json.dumps(item) + "\n")
    pq.write_table(
        pa.Table.from_pylist(records), release / "manifests/examples.parquet", compression="zstd"
    )
    (release / "reports/exclusions.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in excluded)
    )
    (release / "manifests/sabdab2-shards.json").write_text(json.dumps(inventory, indent=2) + "\n")
    summary = {
        "source_examples": len(build),
        "processed_examples": len(records),
        "excluded_examples": len(excluded),
        "split_counts": dict(Counter(r["split"] for r in records)),
        "exclusion_reasons": dict(Counter(r["reason"].split(":", 1)[0] for r in excluded)),
    }
    (release / "reports/processing-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
