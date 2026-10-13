"""Merge complete, frozen AsEP confirmation shards without fitting models.

Run with ``python -m gnn_extensions.asep_merge --protocol MASTER.json
--output MERGED.json SEED0.json SEED1.json ...``. Every frozen variant/seed
must occur exactly once before paired comparisons are recomputed across seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from . import asep_experiment as engine


FROZEN_CONFIG_FIELDS = (
    "variants", "seeds", "epochs", "dim", "features", "train_limit", "val_limit",
    "batch_size", "lr", "weight_decay", "eval_every", "contact_weight",
    "dice_weight", "count_weight", "ranking_weight", "temperature", "batched", "surface",
)


def _digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _validate_split(split: dict) -> None:
    if not isinstance(split, dict) or set(split) != {"train", "val", "test"}:
        raise ValueError("Confirmation split must contain train, val and test")
    seen = set()
    for name, identifiers in split.items():
        if (not isinstance(identifiers, list) or not identifiers
                or any(not isinstance(identifier, str) for identifier in identifiers)):
            raise ValueError(f"Invalid or empty {name} split")
        if len(set(identifiers)) != len(identifiers):
            raise ValueError(f"Duplicate IDs in {name} split")
        if seen.intersection(identifiers):
            raise ValueError("Complex IDs cross confirmation split boundaries")
        seen.update(identifiers)


def _verify_pairing_sources(hashes: dict) -> None:
    # paired() reads grouping metadata at merge time. Check both that metadata
    # and the actual implementation instead of trusting only shard assertions.
    sources = {
        "src/gnn_extensions/asep_experiment.py": Path(engine.__file__).resolve(),
        "results/asep_sequence_groups.json": engine.ROOT / "results/asep_sequence_groups.json",
    }
    normalized = {key.replace("\\", "/"): value for key, value in hashes.items()}
    for name, path in sources.items():
        if name not in normalized or not path.is_file() or _digest(path) != normalized[name]:
            raise ValueError(f"Current paired-comparison source differs from frozen protocol: {name}")


def merge_confirmations(protocol_path: str | Path, shard_paths: list[str | Path]) -> dict:
    """Validate complete shards, then return merged runs and paired statistics.

    This function only reads result/protocol files and the frozen pairing sources.
    It never loads model checkpoints, dataset tensors or labels for prediction.
    """
    protocol_path = Path(protocol_path).resolve()
    frozen = _read_object(protocol_path)
    protocol_digest = _digest(protocol_path)
    missing_fields = [name for name in FROZEN_CONFIG_FIELDS if name not in frozen]
    if missing_fields:
        raise ValueError(f"Frozen protocol lacks configuration fields: {missing_fields}")
    variants, seeds = frozen["variants"], frozen["seeds"]
    if (not isinstance(variants, list) or not variants
            or any(not isinstance(variant, str) for variant in variants)
            or len(set(variants)) != len(variants)):
        raise ValueError("Frozen variants must be a nonempty unique list")
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Frozen seeds must be a nonempty unique integer list")
    hashes = frozen.get("hashes")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Frozen protocol lacks source hashes")
    if not shard_paths:
        raise ValueError("At least one confirmation shard is required")
    _verify_pairing_sources(hashes)

    expected = {(variant, seed) for seed in seeds for variant in variants}
    runs_by_pair, provenance = {}, []
    reference = None
    for argument in shard_paths:
        path = Path(argument).resolve()
        shard = _read_object(path)
        config = shard.get("config", {})
        if config.get("phase") != "confirm":
            raise ValueError(f"Shard is not a confirmation run: {path}")
        if shard.get("frozen_protocol_sha256") != protocol_digest:
            raise ValueError(f"Shard has a different frozen protocol: {path}")
        if shard.get("hashes") != hashes:
            raise ValueError(f"Shard source hashes differ from frozen protocol: {path}")
        for name in FROZEN_CONFIG_FIELDS:
            if name not in config or config[name] != frozen[name]:
                raise ValueError(f"Shard configuration differs from frozen protocol ({name}): {path}")
        shard_index = config.get("seed_shard")
        if shard_index is not None:
            if (type(shard_index) is not int or not 0 <= shard_index < len(seeds)
                    or shard_index not in frozen.get("seed_shards", [])):
                raise ValueError(f"Shard index was not declared in frozen protocol: {path}")
        split = shard.get("split")
        _validate_split(split)
        if reference is None:
            reference = shard
        else:
            for name in ("split", "source", "protocol"):
                if shard.get(name) != reference.get(name):
                    raise ValueError(f"Confirmation shards have inconsistent {name}: {path}")
        runs = shard.get("runs")
        if not isinstance(runs, list) or not runs:
            raise ValueError(f"Shard contains no completed runs: {path}")
        for run in runs:
            if not isinstance(run, dict) or type(run.get("seed")) is not int:
                raise ValueError(f"Invalid confirmation run: {path}")
            pair = (run.get("variant"), run["seed"])
            if pair not in expected:
                raise ValueError(f"Run is outside frozen variant/seed grid: {pair}")
            if shard_index is not None and pair[1] != seeds[shard_index]:
                raise ValueError(f"Run seed contradicts its shard index: {pair}")
            if pair in runs_by_pair:
                raise ValueError(f"Duplicate confirmation variant/seed: {pair}")
            for name in ("val", "test"):
                rows = run.get(name, {}).get("per_complex")
                if (not isinstance(rows, list)
                        or any(not isinstance(row, dict) or "id" not in row or "ap" not in row for row in rows)):
                    raise ValueError(f"Run lacks per-complex {name} AP: {pair}")
                identifiers = [row["id"] for row in rows]
                if len(identifiers) != len(split[name]) or set(identifiers) != set(split[name]):
                    raise ValueError(f"Run has incomplete or duplicate {name} coverage: {pair}")
            runs_by_pair[pair] = run
        provenance.append({"path": str(path), "sha256": _digest(path)})

    missing = expected - runs_by_pair.keys()
    if missing:
        ordered_missing = [(variant, seed) for seed in seeds for variant in variants
                           if (variant, seed) in missing]
        raise ValueError(f"Missing frozen confirmation variant/seed pairs: {ordered_missing}")
    ordered = [runs_by_pair[(variant, seed)] for seed in seeds for variant in variants]
    config = dict(reference["config"])
    # Worker output/checkpoint directories are execution details. Every run keeps
    # its explicit checkpoint path; no single worker directory represents merge.
    config.pop("output", None)
    config.pop("checkpoint_dir", None)
    config["seed_shard"] = None
    return {
        "protocol": reference["protocol"], "config": config,
        "source": reference.get("source"), "split": reference["split"], "hashes": hashes,
        "frozen_protocol_sha256": protocol_digest,
        "frozen_protocol_path": str(protocol_path),
        "merged_from": provenance, "merger_source_sha256": _digest(Path(__file__)),
        "runs": ordered,
        "paired_val_ap": engine.paired(ordered, split="val"),
        "paired_test_ap": engine.paired(ordered, split="test"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output in {args.protocol.resolve(), *(path.resolve() for path in args.shards)}:
        raise ValueError("Merged output cannot overwrite a protocol or source shard")
    merged = merge_confirmations(args.protocol, args.shards)
    merged["config"]["output"] = str(output)
    serialized = json.dumps(merged, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=output.parent,
                                         prefix=output.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(serialized)
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    print(f"Merged {len(merged['runs'])} frozen confirmation runs from {len(args.shards)} shards into {output}")


if __name__ == "__main__":
    main()
