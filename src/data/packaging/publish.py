"""Preflight an export; upload only with --publish and publish readiness last."""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from data.packaging.export import COMPONENTS
from data.packaging.reader import ReleaseReader
from data.packaging.validation import (
    file_hash,
    jsonl,
    safe_path,
    validate_inventory,
    validate_scientific_report,
)
from data.paths import data_root


def preflight(root: Path) -> tuple[dict, list[dict]]:
    metadata = json.loads((root / "release.json").read_text())
    if metadata.get("status") != "prepared" or metadata.get("published"):
        raise ValueError("Publication requires an unpublished prepared export")
    if metadata.get("intended_visibility") != "public":
        raise ValueError("This publisher requires an explicitly public export")
    inventory = json.loads((root / "manifests/export-files.json").read_text())
    validate_scientific_report(root, metadata["counts"])
    summary = validate_inventory(root, inventory)
    allowed = {r["path"] for r in inventory} | {"release.json", "manifests/export-files.json"}
    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and not p.name.startswith("._")
    }
    if actual != allowed:
        raise ValueError(f"Export directory differs from allowlist: {sorted(actual ^ allowed)}")
    print(
        json.dumps(
            {
                "status": "preflight_passed",
                **summary,
                "components": metadata["available_components"],
            },
            indent=2,
        )
    )
    return metadata, inventory


def git_blob_hash(path: Path) -> str:
    digest = hashlib.sha1()  # Git blob identity for small, non-LFS files, not a security digest.
    digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_remote(api, repository: str, commit: str, root: Path, inventory: list[dict]) -> dict:
    """Verify LFS SHA-256/Git blob identities at a pinned uploaded commit."""
    checked = 0
    for start in range(0, len(inventory), 100):
        batch = inventory[start : start + 100]
        remote = {
            item.path: item
            for item in api.get_paths_info(
                repository,
                paths=[r["path"] for r in batch],
                repo_type="dataset",
                revision=commit,
            )
        }
        for item in batch:
            received = remote.get(item["path"])
            if received is None or received.size != item["size_bytes"]:
                raise ValueError(f"Remote size/membership mismatch: {item['path']}")
            lfs = received.lfs
            if lfs is not None:
                if lfs.sha256 != item["sha256"]:
                    raise ValueError(f"Remote LFS checksum mismatch: {item['path']}")
            elif received.blob_id != git_blob_hash(safe_path(root, item["path"])):
                raise ValueError(f"Remote Git blob mismatch: {item['path']}")
            checked += 1
    return {"files_verified": checked, "lfs_sha256_or_git_blob_verified": True}


def verify_remote_samples(
    repository: str, commit: str, root: Path, cache: Path, components: list[str]
):
    """Download one indexed record per component and read its referenced payloads."""
    from huggingface_hub import hf_hub_download

    sampled = []
    for component in components:
        spec = COMPONENTS[component]
        record = next(r for r in jsonl(root / spec["index"]) if r.get("status") != "excluded")
        references = (
            record["artifacts"] if component != "embeddings" else {"embedding": record["artifact"]}
        )
        # Download to a separate SSD-backed verification tree, never the live export.
        for shard in sorted({ref["shard"] for ref in references.values()}):
            hf_hub_download(
                repository, shard, repo_type="dataset", revision=commit, local_dir=cache
            )
        with ReleaseReader(cache) as reader:
            for reference in references.values():
                reader.read_artifact(reference)
        sampled.append(
            {
                "component": component,
                "id": record.get("example_id", record.get("chain_id", record.get("sequence_id"))),
                "artifact_members_verified": len(references),
            }
        )
    return sampled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument(
        "--release-id", default="v0.1.0-draft", help="Frozen export directory and tag ID"
    )
    parser.add_argument("--repo-id", default="triad/atomic-epitope-structures")
    parser.add_argument("--revision", default="main", help="Publication branch (created if absent)")
    parser.add_argument(
        "--publish", action="store_true", help="Upload and verify, then publish ready"
    )
    args = parser.parse_args()
    root = data_root(args.data_root)
    # Keep the potentially large model/upload/download chunk caches on configured storage.
    # Leave HF_HOME unchanged so existing user authentication remains available.
    os.environ.setdefault("HF_HUB_CACHE", str(root / "cache/huggingface/hub"))
    os.environ.setdefault("HF_XET_CACHE", str(root / "cache/huggingface/xet"))
    export = safe_path(root / "exports", args.release_id)
    metadata, inventory = preflight(export)
    if metadata["release_id"] != args.release_id:
        raise ValueError("Export metadata and selected frozen export ID disagree")
    if not args.publish:
        print("Dry run only; use --publish for the already-authorized public destination.")
        return
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    refs = api.list_repo_refs(args.repo_id, repo_type="dataset")
    tags = {tag.name for tag in refs.tags}
    if args.revision in tags:
        raise ValueError("Publication revision must be a branch, not an existing release tag")
    if args.revision not in {branch.name for branch in refs.branches}:
        api.create_branch(args.repo_id, branch=args.revision, repo_type="dataset", exist_ok=True)
    info = api.dataset_info(args.repo_id, revision=args.revision)
    if info.private:
        raise ValueError("Destination is private; expected the authorized public dataset")
    if args.release_id in tags:
        raise ValueError("Release tag already exists; publish a new version instead")
    existing = set(
        api.list_repo_files(args.repo_id, repo_type="dataset", revision=args.revision)
    ) - {".gitattributes"}
    if "release.json" in existing:
        current = api.hf_hub_download(
            args.repo_id,
            "release.json",
            repo_type="dataset",
            revision=args.revision,
            local_dir=root / "publication-preflight" / args.release_id,
        )
        if json.loads(Path(current).read_text()).get("status") == "ready":
            raise ValueError("Destination already has a ready release; do not replace it in place")
    allowed = [r["path"] for r in inventory] + ["manifests/export-files.json", "release.json"]
    unexpected = existing - set(allowed)
    if unexpected:
        raise ValueError(f"Remote repository contains unallowlisted files: {sorted(unexpected)}")
    result = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=export,
        allow_patterns=allowed,
        parent_commit=info.sha,
        revision=args.revision,
        commit_message=f"Upload prepared {args.release_id} processed data",
    )
    uploaded_commit = result.oid
    remote_files = set(
        api.list_repo_files(args.repo_id, repo_type="dataset", revision=uploaded_commit)
    ) - {".gitattributes"}
    if remote_files != set(allowed):
        raise ValueError("Uploaded commit contains files outside the frozen export allowlist")
    # Control files are checked remotely too; only their final ready versions are mutable.
    controls = [
        {
            "path": name,
            "size_bytes": (export / name).stat().st_size,
            "sha256": file_hash(export / name),
        }
        for name in ("release.json", "manifests/export-files.json")
    ]
    verification = verify_remote(api, args.repo_id, uploaded_commit, export, inventory + controls)
    verification["samples"] = verify_remote_samples(
        args.repo_id,
        uploaded_commit,
        export,
        root / "publication-verification" / args.release_id,
        metadata["available_components"],
    )
    verification.update(
        status="passed",
        data_revision=uploaded_commit,
        verified_at=datetime.now(UTC).isoformat(),
        publication_branch=args.revision,
    )
    ready = {
        **metadata,
        "status": "ready",
        "published": True,
        "repository": args.repo_id,
        "publication_branch": args.revision,
        "data_revision": uploaded_commit,
        "verified_at": verification["verified_at"],
        "export_inventory_sha256": file_hash(export / "manifests/export-files.json"),
    }
    ready_bytes = (json.dumps(ready, indent=2) + "\n").encode()
    report_bytes = (json.dumps(verification, indent=2) + "\n").encode()
    # The ready marker and its verification report appear only after the data checks pass.
    final = api.create_commit(
        repo_id=args.repo_id,
        repo_type="dataset",
        parent_commit=uploaded_commit,
        revision=args.revision,
        commit_message=f"Mark verified {args.release_id} ready",
        operations=[
            CommitOperationAdd(path_in_repo="release.json", path_or_fileobj=ready_bytes),
            CommitOperationAdd(
                path_in_repo="reports/publication-verification.json", path_or_fileobj=report_bytes
            ),
        ],
    )
    api.create_tag(args.repo_id, tag=args.release_id, repo_type="dataset", revision=final.oid)
    (export / "release.json").write_bytes(ready_bytes)
    (export / "reports/publication-verification.json").write_bytes(report_bytes)
    print(
        json.dumps(
            {
                "repository": args.repo_id,
                "branch": args.revision,
                "status": "ready",
                "revision": final.oid,
                "tag": args.release_id,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
