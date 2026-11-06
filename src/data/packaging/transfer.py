"""Upload an already verified export with one streaming transfer worker.

Run scientific validation and export preparation on the VM first. This entry point
uses only the standard library and huggingface_hub, so a transfer client does not
load array libraries or model dependencies. Readiness is published separately after
remote verification.
"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-root", type=Path, required=True)
    parser.add_argument("--repo-id", default="triad/atomic-epitope-structures")
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    root = args.export_root.expanduser().resolve()
    if root.is_relative_to("/Volumes") and not os.path.ismount(Path("/Volumes") / root.parts[2]):
        raise ValueError("External storage is not mounted")
    metadata = json.loads((root / "release.json").read_text())
    if metadata.get("status") != "prepared" or metadata.get("intended_visibility") != "public":
        raise ValueError("Expected a prepared public export")
    inventory = json.loads((root / "manifests/export-files.json").read_text())
    allowed = [item["path"] for item in inventory] + ["release.json", "manifests/export-files.json"]
    # Set these before importing the Hub client: keep transfer buffers small and serial.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_branch(args.repo_id, branch=args.revision, repo_type="dataset", exist_ok=True)
    unexpected = (
        set(api.list_repo_files(args.repo_id, repo_type="dataset", revision=args.revision))
        - set(allowed)
        - {".gitattributes"}
    )
    if unexpected:
        raise ValueError("Destination contains files outside the verified export allowlist")
    operations = [
        CommitOperationAdd(path_in_repo=relative, path_or_fileobj=root / relative)
        for relative in allowed
    ]
    result = api.create_commit(
        repo_id=args.repo_id,
        repo_type="dataset",
        operations=operations,
        revision=args.revision,
        num_threads=1,
        commit_message=f"Transfer prepared {metadata['release_id']} export",
    )
    print(
        json.dumps(
            {"status": "uploaded_prepared", "commit": result.oid, "revision": args.revision}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
