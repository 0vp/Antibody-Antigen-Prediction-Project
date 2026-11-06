"""Inspect the official release without changing split membership or raw structures."""

import csv
from collections import Counter
from pathlib import Path

from data.download import VERSION
from data.preprocessing.sabdab2.sources import source_file


def inspect_release(root: Path) -> dict:
    """Verify instance files and summarize protein-antigen availability by source split."""
    release = root / "raw" / "sabdab2" / VERSION / "extracted"
    if not (release / ".complete").exists():
        raise ValueError("Run epitope-data prepare before inspecting the release")
    directory = release / "splits_final"
    counts: Counter = Counter()
    identifiers: set[str] = set()
    missing = []
    with (directory / "abag_split.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            identifier = row["INSTANCE"]
            if identifier in identifiers:
                raise ValueError(f"Duplicate instance: {identifier}")
            identifiers.add(identifier)
            if not source_file(directory, identifier).is_file():
                missing.append(identifier)
            counts["structures"] += 1
            if "PROTEIN" in row["agtypes"].split("/"):
                counts["protein_antigen"] += 1
                counts[f"protein_antigen_{row['ab_ag_split']}"] += 1
    if missing:
        raise ValueError(f"Missing {len(missing)} structure files: {missing[:5]}")
    return {"version": VERSION, "split_file": "abag_split.csv", "counts": dict(counts)}
