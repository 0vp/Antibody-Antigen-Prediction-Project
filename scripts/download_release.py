"""Download the components the interaction head needs from the published release.

The full ``v0.1.0`` tag is about 67 GB because of the PDB-REDO pretraining
graphs. Supervised training needs only the SAbDab2 component, the frozen
sequence features and the manifests, so this fetches that subset by default.

    uv run --with huggingface_hub python scripts/download_release.py \
        --local-dir "$PROJECT_DATA_ROOT/downloads/v0.1.0-supervised-augmented"

Set the Hugging Face and Xet caches onto the same large volume before running,
as the data handoff documentation requires, for example::

    export HF_HOME=/mnt/data/hf
    export HF_XET_CACHE=/mnt/data/hf/xet

The tag is immutable: pin it in every run you report a number from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DATASET = "triad/atomic-epitope-structures"
DEFAULT_REVISION = "v0.1.0-supervised-augmented"

# Supervised graphs, labels, CDR, frozen sequence features, manifests and the
# provenance a reported result must cite. PDB-REDO graphs are excluded.
SUPERVISED_PATTERNS = [
    "manifests/**",
    "sabdab2/**",
    "shared/embeddings/**",
    "reports/**",
    "provenance/**",
    "*.md",
    "*.json",
]
PRETRAINING_PATTERNS = ["manifests/**", "pdb_redo/**", "*.md", "*.json"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument(
        "--components",
        choices=["supervised", "pretraining", "all"],
        default="supervised",
        help="'pretraining' pulls the large unlabeled PDB-REDO graph corpus",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("install huggingface_hub, e.g. uv run --with huggingface_hub ...", file=sys.stderr)
        return 1

    patterns = {
        "supervised": SUPERVISED_PATTERNS,
        "pretraining": PRETRAINING_PATTERNS,
        "all": None,
    }[args.components]

    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    if "HF_HOME" not in os.environ:
        print("warning: HF_HOME is unset; the cache will land in your home directory")

    snapshot_download(
        repo_id=args.dataset,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(local_dir),
        allow_patterns=patterns,
        max_workers=args.max_workers,
    )

    marker = local_dir / "release.json"
    if marker.exists():
        release = json.loads(marker.read_text())
        ready = release.get("status") == "ready" and release.get("published") is True
        print(f"release.json: status={release.get('status')} published={release.get('published')}")
        if not ready:
            print("warning: this is not a ready, published release", file=sys.stderr)
    manifest = local_dir / "manifests" / "examples.jsonl"
    if manifest.exists():
        with manifest.open() as stream:
            print(f"examples.jsonl rows: {sum(1 for line in stream if line.strip())}")
    else:
        print("warning: manifests/examples.jsonl is missing", file=sys.stderr)
    print(f"downloaded {args.dataset}@{args.revision} to {local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
