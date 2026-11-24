"""Pinned, resumable, checksum-verified download of the release's pdb_redo component.

Pretraining consumes the unlabeled ``pdb_redo`` chain graphs. This script fetches them
from the published Hugging Face dataset at an immutable commit, verifies every byte
against the release's own ``manifests/export-files.json`` inventory, and writes a
transfer receipt. It never downloads the supervised components.

Run it with the Hub cache pointed outside ``$HOME`` (see ``scripts/pretrain/env.sh``)::

    uv run --with huggingface_hub python scripts/pretrain/download_pdb_redo.py \
        --data-root "$PROJECT_DATA_ROOT"

Re-running is safe: files whose size and SHA-256 already match are skipped, so an
interrupted transfer resumes without refetching verified shards.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path

REPO_ID = "triad/atomic-epitope-structures"
# The ready marker of tag v0.1.0 pins this commit. A tag can move; a commit cannot.
REVISION = "064869a9c20b9fe00380e7b2c592ad883a555599"
RELEASE_ID = "v0.1.0"
COMPONENT = "pdb_redo"

# Documentation and provenance that make the downloaded copy self-describing.
ROOT_FILES = ("README.md", "SCHEMA.md", "PROCESSING.md", "LICENSES.md")
# Indices needed to iterate the component. The big supervised manifests stay remote.
MANIFEST_FILES = ("manifests/pdb_redo.jsonl", "manifests/pdbredo-shards.json")
# Everything under this prefix belongs to the component: graph shards and split provenance.
COMPONENT_PREFIX = "pdb_redo/"

CHUNK_BYTES = 8 * 1024 * 1024


def file_digest(path: Path) -> str:
    """Return the SHA-256 of a file read in bounded chunks.

    Input: an existing path. Output: 64 lowercase hex characters. Memory stays bounded
    by ``CHUNK_BYTES`` regardless of file size, so 270 MB shards do not inflate RSS.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def verified(path: Path, entry: dict) -> bool:
    """Report whether ``path`` already matches the inventory's size and SHA-256.

    Input: a local path and an inventory entry with ``size_bytes`` and ``sha256``.
    Output: ``True`` only when the file exists and both match. A size mismatch short
    circuits before hashing, which keeps resume cheap for truncated transfers.
    """
    if not path.is_file() or path.stat().st_size != entry["size_bytes"]:
        return False
    return file_digest(path) == entry["sha256"]


def require_hub_cache_outside_home() -> None:
    """Fail unless the Hub cache is configured away from the 100 GB ``$HOME`` quota.

    Guarantees that importing ``huggingface_hub`` cannot populate ``$HOME``. Mila's
    ``$HOME`` is a backed-up 100 GB volume meant for code, not 52 GiB of shards.
    """
    configured = os.environ.get("HF_HOME")
    if not configured:
        raise ValueError("Set HF_HOME outside $HOME before running (see scripts/pretrain/env.sh).")
    home = Path.home().resolve()
    if Path(configured).expanduser().resolve().is_relative_to(home):
        raise ValueError(f"HF_HOME must not live under $HOME: {configured}")


def load_inventory(download, root: Path) -> list[dict]:
    """Fetch the release marker and the immutable file inventory it pins.

    Input: a ``hf_hub_download``-compatible callable and the local release directory.
    Output: the inventory entries. Raises when the remote release is not a published,
    ready ``v0.1.0`` carrying the ``pdb_redo`` component, so an unfinished build or a
    moved tag can never be mistaken for a training release.
    """
    marker = json.loads(Path(download("release.json")).read_text())
    if marker.get("status") != "ready" or not marker.get("published"):
        raise ValueError(f"Release is not ready/published: {marker.get('status')}")
    if marker.get("release_id") != RELEASE_ID:
        raise ValueError(f"Expected release {RELEASE_ID}, found {marker.get('release_id')}")
    if COMPONENT not in marker.get("available_components", []):
        raise ValueError(f"Release does not provide the {COMPONENT} component")
    inventory = json.loads(Path(download("manifests/export-files.json")).read_text())
    if not isinstance(inventory, list) or not inventory:
        raise ValueError("export-files.json must be a non-empty list of file entries")
    (root / "provenance").mkdir(parents=True, exist_ok=True)
    return inventory


def select(inventory: list[dict]) -> list[dict]:
    """Choose the component's files from the whole-release inventory.

    Input: every inventory entry. Output: the documentation, the two pdb_redo indices
    and every file under ``pdb_redo/``, with no supervised, embedding or augmentation
    payload. Raises when a required index is absent from the inventory.
    """
    wanted = ROOT_FILES + MANIFEST_FILES
    chosen = [e for e in inventory if e["path"] in wanted or e["path"].startswith(COMPONENT_PREFIX)]
    missing = sorted(set(wanted) - {e["path"] for e in chosen})
    if missing:
        raise ValueError(f"Release inventory is missing required files: {missing}")
    return sorted(chosen, key=lambda e: e["path"])


def fetch(download, root: Path, entry: dict) -> tuple[str, bool]:
    """Download one inventory entry unless the local copy already verifies.

    Input: the download callable, the release directory and one inventory entry.
    Output: ``(path, downloaded)``. Guarantees that on return the local file matches
    the inventory's size and SHA-256 exactly, or the call raised.
    """
    target = root / entry["path"]
    if verified(target, entry):
        return entry["path"], False
    download(entry["path"])
    if not verified(target, entry):
        raise ValueError(f"Checksum or size mismatch after download: {entry['path']}")
    return entry["path"], True


def main() -> None:
    """Download and verify the pdb_redo component, then write a transfer receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", help="Existing storage root; defaults to PROJECT_DATA_ROOT")
    parser.add_argument("--revision", default=REVISION, help="Immutable dataset commit")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="List the plan without fetching")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be between 1 and 16")
    require_hub_cache_outside_home()

    configured = args.data_root or os.environ.get("PROJECT_DATA_ROOT")
    if not configured:
        parser.error("Set PROJECT_DATA_ROOT or pass --data-root")
    data_root = Path(configured).expanduser().resolve()
    if not data_root.is_dir():
        raise ValueError(f"Data root must already exist: {data_root}")
    root = data_root / "releases" / RELEASE_ID
    root.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download

    def download(path: str) -> str:
        return hf_hub_download(
            repo_id=REPO_ID,
            filename=path,
            repo_type="dataset",
            revision=args.revision,
            local_dir=str(root),
        )

    inventory = load_inventory(download, root)
    selected = select(inventory)
    total = sum(e["size_bytes"] for e in selected)
    print(f"{len(selected)} files, {total / 2**30:.1f} GiB, revision {args.revision}", flush=True)
    if args.dry_run:
        for entry in selected:
            print(f"  {entry['size_bytes']:>12,}  {entry['path']}", flush=True)
        return

    fetched = 0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, download, root, entry) for entry in selected]
        for future in concurrent.futures.as_completed(futures):
            path, downloaded = future.result()
            fetched += downloaded
            done += 1
            if downloaded or done % 25 == 0:
                state = "get " if downloaded else "have"
                print(f"  [{done}/{len(selected)}] {state} {path}", flush=True)

    receipt = {
        "repo_id": REPO_ID,
        "revision": args.revision,
        "release_id": RELEASE_ID,
        "component": COMPONENT,
        "files": len(selected),
        "bytes": total,
        "downloaded_now": fetched,
        "already_present": len(selected) - fetched,
        "inventory_sha256": hashlib.sha256(
            json.dumps(selected, sort_keys=True).encode()
        ).hexdigest(),
        "verification": "size and sha256 checked against manifests/export-files.json",
    }
    path = root / "provenance" / "pdb-redo-download-receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Verified {len(selected)} files ({total / 2**30:.1f} GiB). Receipt: {path}", flush=True)


if __name__ == "__main__":
    main()
