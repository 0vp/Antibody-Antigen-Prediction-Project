"""VM-only download, scientific verification, publication and import of the preview."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime


def main():
    if sys.platform == "darwin":
        raise RuntimeError("Run release verification/publication on the VM; Mac is transfer-only")
    from data.packaging.export import collect
    from data.packaging.publish import preflight, verify_remote
    from data.packaging.validation import (
        file_hash,
        safe_path,
        validate_inventory,
        validate_scientific_report,
    )
    from data.paths import data_root

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--repo-id", default="triad/atomic-epitope-structures")
    parser.add_argument("--revision", default="supervised-v0.1.0")
    parser.add_argument("--release-id", default="v0.1.0-supervised")
    parser.add_argument("--max-wait-hours", type=float, default=7.0)
    args = parser.parse_args()
    root = data_root(args.data_root)
    os.environ.setdefault("HF_HUB_CACHE", str(root / "cache/huggingface/hub"))
    os.environ.setdefault("HF_XET_CACHE", str(root / "cache/huggingface/xet"))
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    live = root / "releases/v0.1.0-draft"
    state_path = live / "provenance/cloud-preview-publication-state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint(stage, **values):
        state = {"stage": stage, "updated_at": datetime.now(UTC).isoformat(), **values}
        temporary = state_path.with_suffix(".partial")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(state_path)
        print(json.dumps(state), flush=True)

    metadata_root = root / "publication-staging" / args.release_id
    export = root / "exports" / args.release_id
    deadline = time.monotonic() + args.max_wait_hours * 3600
    checkpoint("waiting_for_prepared_upload", status="running")
    while time.monotonic() < deadline:
        commit = api.dataset_info(args.repo_id, revision=args.revision).sha
        files = set(api.list_repo_files(args.repo_id, repo_type="dataset", revision=commit))
        if {"release.json", "manifests/export-files.json"}.issubset(files):
            break
        time.sleep(30)
    else:
        checkpoint("waiting_for_prepared_upload", status="failed", reason="upload_wait_expired")
        raise TimeoutError("Prepared preview did not arrive before the bounded wait expired")

    for attempt in range(1, 5):
        try:
            # Pin all reads to one immutable commit, not a moving branch.
            commit = api.dataset_info(args.repo_id, revision=args.revision).sha
            for name in ("release.json", "manifests/export-files.json"):
                hf_hub_download(
                    args.repo_id,
                    name,
                    repo_type="dataset",
                    revision=commit,
                    local_dir=metadata_root,
                )
            metadata = json.loads((metadata_root / "release.json").read_text())
            inventory = json.loads((metadata_root / "manifests/export-files.json").read_text())
            if metadata["release_id"] != args.release_id or set(
                metadata["available_components"]
            ) != {"sabdab2", "embeddings"}:
                raise ValueError("Unexpected preview identity or component scope")
            if {key: value["records"] for key, value in metadata["counts"].items()} != {
                "sabdab2": 6150,
                "embeddings": 6090,
            }:
                raise ValueError(
                    "Preview counts differ from the independently verified canonical handoff"
                )
            allowed = [item["path"] for item in inventory] + [
                "release.json",
                "manifests/export-files.json",
            ]
            for relative in allowed:
                safe_path(export, relative)
            if metadata.get("status") == "ready":
                allowed.append("reports/publication-verification.json")
            checkpoint(
                "downloading_prepared_preview", status="running", commit=commit, attempt=attempt
            )
            snapshot_download(
                args.repo_id,
                repo_type="dataset",
                revision=commit,
                local_dir=export,
                allow_patterns=allowed,
                max_workers=4,
            )
            # Hub bookkeeping is generated locally, not part of the verified file release.
            shutil.rmtree(export / ".cache", ignore_errors=True)
            checkpoint("verifying_preview", status="running", commit=commit)
            if metadata.get("status") == "prepared":
                preflight(export)
            else:
                validate_inventory(export, inventory)
                validate_scientific_report(export, metadata["counts"])
            collect(export, ["sabdab2", "embeddings"])
            checkpoint("publishing_verified_preview", status="running", commit=commit)
            if metadata.get("status") == "prepared":
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "data.packaging.publish",
                        "--data-root",
                        str(root),
                        "--release-id",
                        args.release_id,
                        "--revision",
                        args.revision,
                        "--repo-id",
                        args.repo_id,
                        "--publish",
                    ],
                    check=True,
                )
            else:
                if not metadata.get("published"):
                    raise ValueError("Ready preview marker is not published")
                if metadata.get("export_inventory_sha256") != file_hash(
                    export / "manifests/export-files.json"
                ):
                    raise ValueError("Ready preview inventory pin differs")
                verify_remote(api, args.repo_id, commit, export, inventory)
                refs = api.list_repo_refs(args.repo_id, repo_type="dataset")
                if args.release_id not in {tag.name for tag in refs.tags}:
                    api.create_tag(
                        args.repo_id, tag=args.release_id, repo_type="dataset", revision=commit
                    )
            ready = json.loads((export / "release.json").read_text())
            ready_commit = (
                HfApi(token=False).dataset_info(args.repo_id, revision=args.release_id).sha
            )
            if ready.get("status") != "ready" or not ready.get("published"):
                raise ValueError("Publication did not produce the final ready marker")
            checkpoint("importing_verified_preview", status="running", commit=ready_commit)
            for item in inventory:
                relative = item["path"]
                source = safe_path(export, relative)
                target = safe_path(live, relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            # Keep the source hash provenance separately from the future full export's metadata.
            shutil.copy2(
                export / "provenance/export.json", live / "provenance/supervised-source-export.json"
            )
            imported = {
                "status": "passed",
                "repository": args.repo_id,
                "source_tag": args.release_id,
                "source_ready_commit": ready_commit,
                "source_data_commit": ready["data_revision"],
                "inventory_sha256": file_hash(export / "manifests/export-files.json"),
                "immutable_files_imported": len(inventory),
                "public_release_control_imported": False,
            }
            (live / "provenance/supervised-import.json").write_text(
                json.dumps(imported, indent=2) + "\n"
            )
            checkpoint(
                "ready_and_imported",
                status="passed",
                **{key: value for key, value in imported.items() if key != "status"},
            )
            return
        except Exception as error:
            checkpoint(
                "retrying_preview_pipeline",
                status="retrying" if attempt < 4 else "failed",
                attempt=attempt,
                error_type=type(error).__name__,
                error=str(error),
            )
            if attempt == 4:
                raise
            time.sleep(min(120, 15 * 2 ** (attempt - 1)))


if __name__ == "__main__":
    main()
