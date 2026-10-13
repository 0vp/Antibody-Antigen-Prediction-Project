"""Label-blind, exact-antigen-sequence grouped inner training/validation split.

This split is for continued development after historical official-test exposure.
It does not restore an untouched test, establish homology independence, or use
official-test examples. New confirmation requires a fresh external cohort.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_group_split(eligible_ids, groups, validation_fraction=.2, seed=20261012):
    """Sample groups uniformly, retaining every eligible complex in its group."""
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    if len(eligible_ids) != len(set(eligible_ids)):
        raise ValueError("Duplicate eligible IDs")
    if not eligible_ids or any(identifier not in groups for identifier in eligible_ids):
        raise ValueError("Every eligible complex needs an exact-sequence group")
    unique = sorted({groups[identifier] for identifier in eligible_ids})
    if len(unique) < 2:
        raise ValueError("At least two exact-sequence groups required")
    number = min(len(unique)-1, max(1, math.ceil(len(unique)*validation_fraction)))
    order = np.random.default_rng(seed).permutation(len(unique))
    heldout = {unique[index] for index in order[:number]}
    split = {"train": [identifier for identifier in eligible_ids if groups[identifier] not in heldout],
             "val": [identifier for identifier in eligible_ids if groups[identifier] in heldout]}
    return split


def load_group_split(path, bundle, grouping_path=None):
    """Verify a saved inner split against eligible IDs and exact group metadata."""
    grouping_path = grouping_path or ROOT/"results/asep_sequence_groups.json"
    artifact = json.loads(Path(path).read_text(encoding="utf8"))
    if artifact.get("pool") not in ("train", "train_val"):
        raise ValueError("Inner split pool must be declared")
    pool_keys = ("train",) if artifact["pool"] == "train" else ("train", "val")
    eligible = [identifier for name in pool_keys for identifier in bundle["split"][name]]
    split = artifact["split"]
    if set(split) != {"train", "val"}:
        raise ValueError("Inner split must contain train/val only")
    combined = split["train"]+split["val"]
    if (not split["train"] or not split["val"] or len(set(combined)) != len(combined)
            or set(combined) != set(eligible)):
        raise ValueError("Inner split must partition its eligible pool exactly once")
    if set(combined).intersection(bundle["split"]["test"]):
        raise ValueError("Retired official-test IDs are forbidden in inner split")
    if artifact["provenance"]["grouping_sha256"] != digest(grouping_path):
        raise ValueError("Exact sequence grouping metadata changed")
    groups = json.loads(Path(grouping_path).read_text(encoding="utf8"))["groups"]
    if {groups[identifier] for identifier in split["train"]}.intersection(
            groups[identifier] for identifier in split["val"]):
        raise ValueError("Exact antigen groups cross inner split boundaries")
    expected = make_group_split(eligible, groups, artifact["validation_fraction"], artifact["split_seed"])
    if split != expected:
        raise ValueError("Inner split differs from its deterministic label-blind selection")
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/"data/processed/asep_surface.pt")
    parser.add_argument("--grouping", type=Path, default=ROOT/"results/asep_sequence_groups.json")
    parser.add_argument("--pool", choices=("train", "train_val"), default="train")
    parser.add_argument("--validation-fraction", type=float, default=.2)
    parser.add_argument("--split-seed", type=int, default=20261012)
    parser.add_argument("--output", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace an existing development split")
    bundle = torch.load(args.cache, weights_only=False, map_location="cpu")
    keys = ("train",) if args.pool == "train" else ("train", "val")
    eligible = [identifier for key in keys for identifier in bundle["split"][key]]
    groups = json.loads(args.grouping.read_text(encoding="utf8"))["groups"]
    split = make_group_split(eligible, groups, args.validation_fraction, args.split_seed)
    result = dict(protocol="Exact full antigen SEQRES identity grouped inner development split; no labels or performance used",
                  pool=args.pool, validation_fraction=args.validation_fraction, split_seed=args.split_seed,
                  split=split, counts={name: dict(complexes=len(ids), exact_antigen_groups=len({groups[i] for i in ids}))
                                       for name, ids in split.items()},
                  exact_sequence_overlap=0,
                  limitations=["Exact identity grouping does not exclude homologous proteins.",
                               "This is inner development validation, not a new untouched test.",
                               "Previously observed official-test examples are excluded entirely."],
                  provenance=dict(cache_path=str(args.cache.resolve()), cache_sha256=digest(args.cache),
                                  grouping_path=str(args.grouping.resolve()), grouping_sha256=digest(args.grouping),
                                  script_path=str(Path(__file__).resolve()), script_sha256=digest(__file__)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    load_group_split(args.output, bundle, args.grouping)
    print(json.dumps({"path": str(args.output), "counts": result["counts"], "exact_sequence_overlap": 0}, indent=2))


if __name__ == "__main__":
    main()
