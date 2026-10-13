"""Integrity-checked three-seed external DEVELOPMENT summary for MPNN arms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .development_summary import summarize
from .inner_split import digest

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=ROOT/"results/external_development_mpnn_3seed")
    args = parser.parse_args()
    normalized_path, summary_path = args.prefix.with_suffix(".json"), Path(str(args.prefix)+"_summary.json")
    if normalized_path.exists() or summary_path.exists():
        raise FileExistsError("Refusing to replace prior evidence")
    paths = [ROOT/f"results/{name}.json" for name in (
        "mpnn_surface_controls_7", "mpnn_surface_controls_17_27", "mpnn_surface_transfer_7",
        "mpnn_surface_transfer_17", "mpnn_surface_transfer_27")]
    split_path, groups_path = ROOT/"results/sabdab_temporal_split.json", ROOT/"results/sabdab_temporal_sequence_groups.json"
    split = json.loads(split_path.read_text())
    if split["source_sha256"]["sequence_groups"] != digest(groups_path):
        raise ValueError("Sequence grouping differs from frozen assignment")
    normalized = dict(protocol="Normalized completed matched MPNN DEVELOPMENT arms; no held-out confirmation",
                      external_confirmation_evaluated=False, complete=True, inference_ids=split["split"]["dev"],
                      external_split_sha256=digest(split_path), runs=[], sources={})
    identities, feature_hashes = set(), set()
    for path in paths:
        artifact = json.loads(path.read_text())
        config = artifact["config"]
        expected = {(variant, seed) for variant in config["variants"] for seed in config["seeds"]}
        actual = [(run["variant"], run["seed"]) for run in artifact["runs"]]
        if not artifact["complete"] or set(actual) != expected or len(actual) != len(expected):
            raise ValueError("Partial or duplicated experiment grid")
        if artifact["external_confirmation_evaluated"] is not False or artifact["threads"] != 1:
            raise ValueError("Only clean one-thread development experiments accepted")
        if artifact["external_split_sha256"] != normalized["external_split_sha256"]:
            raise ValueError("External split differs")
        if "external_cache_sha256" in normalized and artifact["external_cache_sha256"] != normalized["external_cache_sha256"]:
            raise ValueError("External cache differs")
        normalized["external_cache_sha256"] = artifact["external_cache_sha256"]
        if artifact["feature_cache_sha256"] is not None:
            feature_hashes.add(artifact["feature_cache_sha256"])
        if any(digest(ROOT/source) != sha for source, sha in artifact["hashes"].items()):
            raise ValueError("Experiment source changed")
        normalized["sources"][str(path)] = digest(path)
        for run in artifact["runs"]:
            identity = run["variant"], run["seed"]
            if identity in identities or digest(ROOT/run["checkpoint"]) != run["checkpoint_sha256"]:
                raise ValueError("Duplicated identity or changed selected checkpoint")
            identities.add(identity)
            normalized["runs"].append(dict(family="mpnn", **run))
    if len(feature_hashes) != 1 or identities != {(variant, seed) for variant in ("baseline", "capacity", "random", "pretrained") for seed in (7, 17, 27)}:
        raise ValueError("Incompatible features or incomplete matched three-seed matrix")
    groups = json.loads(groups_path.read_text())["groups"]
    result = summarize([normalized], split, groups, "mpnn", ["baseline", "capacity", "random", "pretrained"], [7, 17, 27])
    for control in ("capacity", "random"):
        contrast = summarize([normalized], split, groups, "mpnn", [control, "pretrained"], [7, 17, 27], baseline=control)
        result["paired_comparisons"].update(contrast["paired_comparisons"])
    result["parameter_counts"] = {variant: next(run["params"] for run in normalized["runs"] if run["variant"] == variant)
                                  for variant in result["variants"]}
    result["provenance"] = dict(input_artifact_sha256=normalized["sources"], groups_sha256=digest(groups_path),
                                split_sha256=digest(split_path), normalizer_sha256=digest(__file__),
                                feature_cache_sha256=next(iter(feature_hashes)))
    normalized_path.write_text(json.dumps(normalized, indent=2, allow_nan=False), encoding="utf8")
    summary_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({key: result[key] for key in ("mean_ap", "per_seed_ap", "paired_comparisons", "parameter_counts")}, indent=2))


if __name__ == "__main__":
    main()
