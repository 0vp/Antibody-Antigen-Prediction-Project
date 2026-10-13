"""Normalize the fixed nine-cell PST DEV grid and three declared contrasts.

Reads completed prediction JSON only. No model, dataset label, or confirmation
prediction is loaded. The extra raw-ESM reference is the existing matched-budget
24-epoch ProteinMPNN-family baseline, distinct from PST's near-identical None
features because small numerical feature differences may alter training.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from .development_summary import digest, summarize

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("none", "empty", "graph")
SEEDS = (7, 17, 27)
FAMILY = "pst24"


def normalize(shards, strong, master, master_sha):
    if len(shards) != 3:
        raise ValueError("Exactly three completed PST seed shards required")
    selected, manifest_hashes = {}, set()
    for shard in shards:
        if shard.get("complete") is not True or shard.get("external_confirmation_evaluated") is not False:
            raise ValueError("PST shard must be complete and development only")
        if shard["master_protocol_sha256"] != master_sha or shard["split"] != master["split"]:
            raise ValueError("PST master or inner split differs")
        if shard["hashes"] != master["hashes"]:
            raise ValueError("PST frozen sources differ")
        if shard["config"]["epochs"] != 24 or shard["config"]["variants"] != list(ARMS):
            raise ValueError("PST fixed budget or arms differ")
        for key in ("dataset_cache_sha256", "external_split_sha256", "external_development_cache_sha256", "external_development_ids"):
            if shard[key] != master[key]:
                raise ValueError("PST data identity differs")
        manifest_hashes.add(shard["feature_manifest_sha256"])
        for run in shard["runs"]:
            key = run["variant"], run["seed"]
            if key in selected or key[0] not in ARMS or key[1] not in SEEDS:
                raise ValueError("Duplicate or unexpected PST run")
            if run["params"] != 199723 or max(row["epoch"] for row in run["history"]) != 24:
                raise ValueError("PST architecture or completed budget differs")
            selected[key] = run
    if set(selected) != {(arm, seed) for arm in ARMS for seed in SEEDS} or len(manifest_hashes) != 1:
        raise ValueError("PST grid missing cells or feature manifests differ")
    for seed in SEEDS:
        if len({selected[arm, seed]["initial_state_sha256"] for arm in ARMS}) != 1:
            raise ValueError("PST arms did not share exact initialization")
    if strong.get("complete") is not True or strong.get("external_confirmation_evaluated") is not False:
        raise ValueError("Strong reference must be complete and development only")
    if (strong["external_cache_sha256"] != master["external_development_cache_sha256"] or
            strong["external_split_sha256"] != master["external_split_sha256"] or
            strong["inference_ids"] != master["external_development_ids"]):
        raise ValueError("Strong reference development cohort differs")
    references = [run for run in strong["runs"] if run["variant"] == "baseline"]
    if len(references) != 3 or {run["seed"] for run in references} != set(SEEDS):
        raise ValueError("Three unique strong-reference seeds required")
    if any(run["params"] != 199723 or max(row["epoch"] for row in run["history"]) != 24 for run in references):
        raise ValueError("Strong reference architecture or budget differs")
    runs = []
    for seed in SEEDS:
        for arm in ARMS:
            run = copy.deepcopy(selected[arm, seed])
            run["family"] = FAMILY
            runs.append(run)
        run = copy.deepcopy(next(run for run in references if run["seed"] == seed))
        run.update(family=FAMILY, variant="strong_baseline")
        runs.append(run)
    return dict(protocol="Complete fixed24epoch PST replacement DEV grid plus matched-budget raw-ESM reference; no confirmation",
                external_confirmation_evaluated=False, complete=True,
                inference_ids=master["external_development_ids"],
                external_cache_sha256=master["external_development_cache_sha256"],
                external_split_sha256=master["external_split_sha256"],
                master_protocol_sha256=master_sha, feature_manifest_sha256=next(iter(manifest_hashes)),
                runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs=3, type=Path)
    parser.add_argument("--master", type=Path, default=ROOT/"results/pst_surface_24_v2_master_protocol.json")
    parser.add_argument("--strong", type=Path, default=ROOT/"results/external_development_mpnn_24epoch_3seed.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/external_development_pst_24epoch_3seed.json")
    parser.add_argument("--summary", type=Path, default=ROOT/"results/external_development_pst_24epoch_3seed_summary.json")
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Refusing to replace completed development evidence")
    master = json.loads(args.master.read_text())
    strong = json.loads(args.strong.read_text())
    for path, sha in strong["sources"].items():
        if digest(path) != sha:
            raise ValueError("Strong reference source artifact changed")
        source = json.loads(Path(path).read_text())
        if (source["config"]["epochs"] != 24 or source["threads"] != 1 or
                source["split"] != master["split"] or source["dataset_cache_sha256"] != master["dataset_cache_sha256"]):
            raise ValueError("Strong reference runtime, budget or inner training cohort differs")
    normalized = normalize([json.loads(path.read_text()) for path in args.shards], strong, master, digest(args.master))
    normalized["sources"] = {str(path): digest(path) for path in args.shards+[args.strong, args.master]}
    split_path = ROOT/"results/sabdab_temporal_split.json"
    groups_path = ROOT/"results/sabdab_temporal_sequence_groups.json"
    split = json.loads(split_path.read_text())
    if digest(split_path) != normalized["external_split_sha256"] or split["source_sha256"]["sequence_groups"] != digest(groups_path):
        raise ValueError("Frozen explicit sequence groups or external split changed")
    groups = json.loads(groups_path.read_text())["groups"]
    comparisons = {reference: summarize([normalized], split, groups, FAMILY, [reference, "graph"], SEEDS, reference)
                   for reference in ("none", "empty", "strong_baseline")}
    result = dict(protocol="Exploratory PST24 DEV analysis of all three predeclared contrasts; no untouched confirmation",
                  external_confirmation_evaluated=False,
                  mean_ap={variant: next(summary["mean_ap"][variant] for summary in comparisons.values() if variant in summary["mean_ap"])
                           for variant in (*ARMS, "strong_baseline")},
                  paired_comparisons={key: value for summary in comparisons.values() for key, value in summary["paired_comparisons"].items()},
                  per_seed_ap={variant: next(summary["per_seed_ap"][variant] for summary in comparisons.values() if variant in summary["per_seed_ap"])
                               for variant in (*ARMS, "strong_baseline")},
                  exact_antigen_sequence_clusters=comparisons["none"]["exact_antigen_sequence_clusters"],
                  development_complexes=comparisons["none"]["development_complexes"],
                  method=comparisons["none"]["method"], limitations=comparisons["none"]["limitations"],
                  provenance=dict(sources=normalized["sources"], groups_sha256=digest(groups_path), script_sha256=digest(__file__)))
    args.output.write_text(json.dumps(normalized, indent=2, allow_nan=False), encoding="utf8")
    args.summary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({key: result[key] for key in ("mean_ap", "per_seed_ap", "paired_comparisons", "exact_antigen_sequence_clusters")}, indent=2))


if __name__ == "__main__":
    main()
