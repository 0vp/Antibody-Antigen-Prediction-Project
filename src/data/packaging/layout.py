"""Initialize draft release directories without copying raw data or claiming processing is done."""

import json
import re
from importlib.resources import files
from pathlib import Path

COMPONENTS = (
    "manifests",
    "provenance",
    "reports",
    "sabdab2/splits",
    "sabdab2/canonical/structures",
    "sabdab2/canonical/atoms",
    "sabdab2/canonical/residues",
    "sabdab2/canonical/mappings",
    "sabdab2/canonical/graphs/atomic",
    "sabdab2/canonical/labels/contact_4a",
    "sabdab2/canonical/labels/epitope_4a",
    "sabdab2/canonical/features/surface",
    "sabdab2/derived/repaired",
    "sabdab2/derived/relaxed",
    "sabdab2/derived/predicted",
    "sabdab2/augmentations/rigid_transforms",
    "sabdab2/augmentations/conformers",
    "pdb_redo/splits",
    "pdb_redo/canonical/chains",
    "pdb_redo/canonical/graphs/atomic",
    "shared/embeddings",
)


def initialize_release(root: Path, release_id: str) -> Path:
    """Create a draft scaffold; reruns preserve existing documentation and metadata."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", release_id):
        raise ValueError("release_id must be one safe directory name")
    destination = root / "releases" / release_id
    for component in COMPONENTS:
        (destination / component).mkdir(parents=True, exist_ok=True)
    templates = files("data.packaging") / "templates"
    for name in ("README.md", "LICENSES.md"):
        target = destination / name
        if not target.exists():
            target.write_text((templates / name).read_text())
    metadata = destination / "release.json"
    if not metadata.exists():
        metadata.write_text(
            json.dumps(
                {
                    "release_id": release_id,
                    "layout_version": 1,
                    "status": "draft",
                    "processed_examples": 0,
                    "available_components": [],
                    "intended_visibility": "private",
                    "published": False,
                    "note": "Scaffold only. Preprocessing and export have not run.",
                },
                indent=2,
            )
            + "\n"
        )
    return destination
