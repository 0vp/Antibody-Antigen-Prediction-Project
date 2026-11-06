"""Publish the independently audited raw source snapshot on its own Hub branch."""

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

from data.packaging.publish import verify_remote
from data.packaging.validation import file_hash, safe_path
from data.paths import data_root

REPOSITORY = "triad/atomic-epitope-structures"
BRANCH = "raw-source-snapshot-2026-11-06"
TAG = "pdb-redo-source-2026-11-06"


def write_json(path: Path, value: dict | list):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(root: Path) -> tuple[Path, dict, list[dict]]:
    release = root / "releases/v0.1.0-draft"
    audit_path = release / "reports/pdbredo-source-archive-audit.json"
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("status") != "passed"
        or audit.get("path_base") != "PROJECT_DATA_ROOT"
        or audit["counts"]["coordinate_files"] != 130008
        or audit["counts"]["total_regular_entries"] != 130010
    ):
        raise ValueError("A complete independent raw source audit is required")
    for relative, expected in audit["inputs"].items():
        if file_hash(safe_path(root, relative)) != expected:
            raise ValueError(f"Stale independent source audit input: {relative}")
    archive = safe_path(root, audit["archive"]["path"])
    if (
        archive.stat().st_size != audit["archive"]["size_bytes"]
        or file_hash(archive) != audit["archive"]["sha256"]
    ):
        raise ValueError("The archive differs from the independently audited bytes")
    source_inventory = safe_path(root, audit["source_inventory"]["path"])
    if file_hash(source_inventory) != audit["source_inventory"]["sha256"]:
        raise ValueError("Source coordinate inventory changed after audit")
    export = root / "exports" / TAG
    export.mkdir(parents=True, exist_ok=True)
    control = export / "source-snapshot.json"
    if control.exists() and json.loads(control.read_text()).get("status") == "ready":
        raise ValueError("Do not replace a ready source snapshot")
    archive_name = "raw/" + archive.name
    target = export / archive_name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.link(archive, target)
    elif not target.samefile(archive):
        raise ValueError("Unexpected existing raw archive export")
    copies = {
        "audit/independent-source-archive-audit.json": audit_path,
        "audit/archive-generation.json": root
        / "archives/pdb-redo-snapshot-2026-11-06-selected.json",
        "provenance/source-coordinate-inventory"
        + "".join(source_inventory.suffixes): source_inventory,
        "provenance/acquisition.json": root / "raw/pdb_redo/snapshot-2026-11-06/acquisition.json",
        "provenance/eligible-coordinate-files.txt": root
        / "raw/pdb_redo/snapshot-2026-11-06/eligible-coordinate-files.txt",
    }
    for relative, source in copies.items():
        destination = safe_path(export, relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    (export / "LICENSES.md").write_text(
        "# PDB-REDO source terms and attribution\n\n"
        "These coordinate files are unmodified PDB-REDO databank files. "
        "The [PDB-REDO usage policy](https://pdb-redo.eu/license) permits commercial "
        "and non-commercial use and redistribution. Attribute PDB-REDO and the original "
        "structural authors; parent PDB entry policies apply where applicable. "
        "Individual source PDB identifiers and original author citations remain in "
        "the coordinate files. This archive adds selection and acquisition provenance "
        "without changing CIF contents.\n"
    )
    (export / "README.md").write_text(
        f"""---
license: other
license_name: pdb-redo-source-policy
license_link: https://huggingface.co/datasets/{REPOSITORY}/blob/{TAG}/LICENSES.md
viewer: false
tags:
  - biology
  - protein-structure
  - reproducibility
---

# Exact PDB-REDO source snapshot

This optional branch preserves the **selected source subset**, not the full current
PDB-REDO databank: 130,008 unchanged coordinate files acquired on 2026-11-06, used by
the processed atomic pretraining release. The original full mirror is separate.
The date identifies acquisition; upstream PDB-REDO is a live service.

Use this snapshot only when `source-snapshot.json` says `status: ready` and
`published: true`. Pin `{TAG}` or its immutable commit. This marker is published
after the independent full archive audit and remote byte checks pass.

The default [processed dataset](https://huggingface.co/datasets/{REPOSITORY}/tree/v0.1.0)
contains graphs, labels, embeddings and training augmentation. It does not require
this raw archive. This branch does not add training examples or change its splits.

The independently audited Zstandard TAR is `{archive_name}`. The audit streams
every member: all selected CIF SHA-256 values must match the final source inventory,
with no duplicate paths, links or extra entries. Two additional members preserve
the exact acquisition record and coordinate selection. The compressed file's SHA-256,
size, complete source inventory and both audit reports accompany this snapshot.

For reproduction, download onto your existing configured data root, check the archive
SHA-256, then decompress/extract on a suitably provisioned worker, for example
`tar --use-compress-program=zstd -xf SNAPSHOT.tar.zst -C EXISTING_RAW_DIRECTORY`.
The extracted layout preserves relative PDB-REDO coordinate paths. Reprocessing must
also use the frozen eligibility/split files, chemical templates and code snapshot
from the processed release. A different live upstream download is not this snapshot.

Read [LICENSES.md](LICENSES.md) and retain PDB-REDO/original author attribution.
"""
    )
    names = sorted([archive_name, *copies, "LICENSES.md", "README.md"])
    inventory = [
        {
            "path": name,
            "size_bytes": safe_path(export, name).stat().st_size,
            "sha256": audit["archive"]["sha256"]
            if name == archive_name
            else file_hash(safe_path(export, name)),
        }
        for name in names
    ]
    write_json(export / "manifests/source-files.json", inventory)
    metadata = {
        "status": "prepared",
        "published": False,
        "snapshot_id": TAG,
        "repository": REPOSITORY,
        "publication_branch": BRANCH,
        "scope": "Exact selected raw PDB-REDO sources; separate from processed release",
        "coordinate_files": 130008,
        "archive": {**audit["archive"], "path": archive_name},
        "inventory_sha256": file_hash(export / "manifests/source-files.json"),
        "independent_audit_sha256": file_hash(audit_path),
    }
    write_json(control, metadata)
    return export, metadata, inventory


def remote_ranges(commit: str, archive: Path, relative: str) -> list[dict]:
    from huggingface_hub import hf_hub_url

    checks = []
    size = archive.stat().st_size
    with archive.open("rb") as stream:
        for start in (0, size - 65536):
            end = start + 65535
            request = Request(
                hf_hub_url(REPOSITORY, relative, repo_type="dataset", revision=commit),
                headers={"Range": f"bytes={start}-{end}"},
            )
            with urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise ValueError("Remote archive range request was not honored")
                if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ValueError("Unexpected remote archive range")
                received = response.read(65537)
            stream.seek(start)
            if received != stream.read(65536):
                raise ValueError("Downloaded archive byte range differs from audited source")
            checks.append(
                {
                    "start": start,
                    "bytes": len(received),
                    "sha256": hashlib.sha256(received).hexdigest(),
                }
            )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = data_root(args.data_root)
    os.environ.setdefault("HF_HUB_CACHE", str(root / "cache/huggingface/hub"))
    os.environ.setdefault("HF_XET_CACHE", str(root / "cache/huggingface/xet"))
    export, metadata, inventory = prepare(root)
    from huggingface_hub import CommitOperationAdd, DatasetCard, HfApi

    DatasetCard.load(str(export / "README.md")).validate(repo_type="dataset")
    if not args.publish:
        print(json.dumps({"status": "preflight_passed", **metadata}), flush=True)
        return
    api = HfApi()
    info = api.dataset_info(REPOSITORY, revision=BRANCH)
    if info.private:
        raise ValueError("Expected the authorized public repository")
    controls = ["manifests/source-files.json", "source-snapshot.json"]
    names = [item["path"] for item in inventory] + controls
    state_path = root / "releases/v0.1.0-draft/provenance/raw-source-publication-state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    existing = set(api.list_repo_files(REPOSITORY, repo_type="dataset", revision=info.sha))
    if existing - {".gitattributes"}:
        if (not state.get("prepared_revision") and state.get("status") != "uploading") or any(
            state.get(key) != metadata[key]
            for key in ("inventory_sha256", "independent_audit_sha256")
        ):
            raise ValueError("Existing source branch is not this recorded prepared publication")
        prepared_revision = state.get("prepared_revision", info.sha)
        state = {**metadata, "prepared_revision": prepared_revision}
        write_json(state_path, state)
    else:
        write_json(state_path, {**metadata, "status": "uploading"})
        prepared = api.create_commit(
            REPOSITORY,
            repo_type="dataset",
            revision=BRANCH,
            parent_commit=info.sha,
            commit_message=f"Archive independently verified {TAG} sources",
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=export / name)
                for name in names
            ],
            num_threads=2,
        )
        prepared_revision = prepared.oid
        state = {**metadata, "prepared_revision": prepared_revision}
        write_json(state_path, state)
    remote_files = set(
        api.list_repo_files(REPOSITORY, repo_type="dataset", revision=prepared_revision)
    )
    if remote_files - {".gitattributes"} != set(names):
        raise ValueError("Raw snapshot remote allowlist mismatch")
    control_inventory = [
        {
            "path": name,
            "size_bytes": (export / name).stat().st_size,
            "sha256": file_hash(export / name),
        }
        for name in controls
    ]
    verification = verify_remote(
        api, REPOSITORY, prepared_revision, export, inventory + control_inventory
    )
    verification["archive_byte_ranges"] = remote_ranges(
        prepared_revision, export / metadata["archive"]["path"], metadata["archive"]["path"]
    )
    verification.update(
        status="passed", data_revision=prepared_revision, verified_at=datetime.now(UTC).isoformat()
    )
    ready = {
        **metadata,
        "status": "ready",
        "published": True,
        "data_revision": prepared_revision,
        "verified_at": verification["verified_at"],
    }
    current = api.dataset_info(REPOSITORY, revision=BRANCH)
    if current.sha == prepared_revision:
        final = api.create_commit(
            REPOSITORY,
            repo_type="dataset",
            revision=BRANCH,
            parent_commit=prepared_revision,
            commit_message=f"Mark verified {TAG} ready",
            operations=[
                CommitOperationAdd(
                    path_in_repo="source-snapshot.json",
                    path_or_fileobj=(json.dumps(ready, indent=2) + "\n").encode(),
                ),
                CommitOperationAdd(
                    path_in_repo="audit/publication-verification.json",
                    path_or_fileobj=(json.dumps(verification, indent=2) + "\n").encode(),
                ),
            ],
        )
        ready_revision = final.oid
        write_json(
            state_path, {**state, "status": "ready_pending_tag", "ready_revision": ready_revision}
        )
    else:
        from huggingface_hub import hf_hub_download

        cache = root / "publication-preflight" / TAG
        control_path = hf_hub_download(
            REPOSITORY,
            "source-snapshot.json",
            repo_type="dataset",
            revision=current.sha,
            local_dir=cache,
        )
        prior = json.loads(Path(control_path).read_text())
        if (
            prior.get("status") != "ready"
            or not prior.get("published")
            or any(
                prior.get(key) != ready[key]
                for key in (
                    "snapshot_id",
                    "data_revision",
                    "archive",
                    "inventory_sha256",
                    "independent_audit_sha256",
                )
            )
        ):
            raise ValueError("Branch changed outside this verified prepared-to-ready transition")
        remote_report = hf_hub_download(
            REPOSITORY,
            "audit/publication-verification.json",
            repo_type="dataset",
            revision=current.sha,
            local_dir=cache,
        )
        prior_verification = json.loads(Path(remote_report).read_text())
        if (
            prior_verification.get("status") != "passed"
            or prior_verification.get("data_revision") != prepared_revision
        ):
            raise ValueError("Existing ready branch lacks the matching verification report")
        ready, verification, ready_revision = prior, prior_verification, current.sha
    tags = {tag.name for tag in api.list_repo_refs(REPOSITORY, repo_type="dataset").tags}
    if TAG in tags:
        if api.dataset_info(REPOSITORY, revision=TAG).sha != ready_revision:
            raise ValueError("Existing source tag points to a different commit")
    else:
        api.create_tag(REPOSITORY, tag=TAG, repo_type="dataset", revision=ready_revision)
    write_json(export / "source-snapshot.json", ready)
    write_json(export / "audit/publication-verification.json", verification)
    write_json(
        state_path,
        {**ready, "prepared_revision": prepared_revision, "ready_revision": ready_revision},
    )
    print(json.dumps({"status": "ready", "tag": TAG, "revision": ready_revision}), flush=True)


if __name__ == "__main__":
    main()
