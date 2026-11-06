"""Framework-independent readers for the versioned, sharded release."""

import gzip
import hashlib
import io
import json
import os
import tarfile
from collections import OrderedDict
from pathlib import Path

import numpy as np


class ReleaseReader:
    """Per-worker bounded shard cache for repeated training reads.

    Construct one reader per loader worker and close it when the worker finishes.
    Handles inherited through a fork are discarded before the first child read.
    """

    def __init__(self, root: str | Path, max_open: int = 8):
        self.root = Path(root).resolve()
        self.max_open = max_open
        if max_open < 1:
            raise ValueError("max_open must be positive")
        self.handles = OrderedDict()
        self.pid = os.getpid()

    def close(self):
        for archive in self.handles.values():
            archive.close()
        self.handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def read_artifact(self, reference: dict):
        if os.getpid() != self.pid:
            self.close()
            self.pid = os.getpid()
        shard = (self.root / reference["shard"]).resolve()
        if not shard.is_relative_to(self.root):
            raise ValueError("Artifact path leaves release directory")
        if shard not in self.handles:
            if len(self.handles) >= self.max_open:
                _, previous = self.handles.popitem(last=False)
                previous.close()
            archive = tarfile.open(shard, "r:")
            archive.getmembers()  # Build the member-name index once per cached shard.
            self.handles[shard] = archive
        archive = self.handles[shard]
        self.handles.move_to_end(shard)
        stream = archive.extractfile(reference["member"])
        if stream is None:
            raise ValueError("Artifact member is not a regular file")
        payload = stream.read()
        stream.close()
        if hashlib.sha256(payload).hexdigest() != reference["sha256"]:
            raise ValueError("Artifact checksum mismatch")
        if reference["member"].endswith(".npz"):
            with np.load(io.BytesIO(payload), allow_pickle=False) as values:
                result = {key: values[key] for key in values.files}
            if "edge_index" in result:
                # Older equivalent graphs omit empty optional uncertainty annotations.
                for key in (
                    "ambiguous_disulfide_candidate_pairs",
                    "suppressed_disulfide_candidate_pairs",
                ):
                    result.setdefault(key, np.empty((2, 0), dtype=np.int32))
            return result
        if reference["member"].endswith(".json.gz"):
            payload = gzip.decompress(payload)
        return json.loads(payload)

    def load_example(self, record: dict, include_labels: bool = True) -> dict:
        result = {
            key: self.read_artifact(record["artifacts"][key])
            for key in ["antibody", "antigen", "antibody_metadata", "antigen_metadata"]
        }
        for partner in ["antibody_metadata", "antigen_metadata"]:
            result[partner].pop("input_rotation", None)
        if include_labels:
            result["labels"] = self.read_artifact(record["artifacts"]["labels"])
        result["example_id"] = record["example_id"]
        result["split"] = record["split"]
        return result


def read_artifact(root: Path, reference: dict):
    """Convenience one-off read. Reuse ReleaseReader during training."""
    with ReleaseReader(root) as reader:
        return reader.read_artifact(reference)


def load_example(root: str | Path, record: dict, include_labels: bool = True) -> dict:
    """Load canonical inputs without implicitly mixing derived data or augmentations."""
    with ReleaseReader(root) as reader:
        return reader.load_example(record, include_labels)
