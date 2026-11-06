"""Resolve external storage without creating an absent SSD mount point."""

import os
from pathlib import Path


def data_root(value: str | None = None) -> Path:
    """Require an explicit root; teammates can choose their own external storage."""
    configured = value or os.environ.get("PROJECT_DATA_ROOT")
    if not configured:
        raise ValueError("Set PROJECT_DATA_ROOT or pass --data-root (see .env.example).")
    root = Path(configured).expanduser().resolve()
    volumes = Path("/Volumes")
    if root.is_relative_to(volumes):
        if len(root.parts) < 3 or not os.path.ismount(volumes / root.parts[2]):
            raise ValueError(f"External volume is not mounted: {root}")
    if not root.is_dir():
        raise ValueError(f"Data root must already exist: {root}")
    return root
