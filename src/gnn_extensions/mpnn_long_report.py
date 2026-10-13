"""Normalize completed 24-epoch ProteinMPNN DEV runs without model calls.

Keeps the original 12-epoch artifacts intact. INNER validation summaries and
trajectory-prefix checks are separate from exploratory external DEV metrics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .development_summary import summarize
from .inner_split import digest

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("baseline", "capacity", "random", "pretrained")
SEEDS = (7, 17, 27)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=ROOT/"results/external_development_mpnn_24epoch_3seed")
    args = parser.parse_args()
    normalized_path = args.prefix.with_suffix(".json")
    summary_path = Path(str(args.prefix)+"_summary.json")
    if normalized_path.exists() or summary_path.exists():
        raise FileExistsError("Refusing to replace prior evidence")
    split_path = ROOT/"results/sabdab_temporal_split.json"
    groups_path = ROOT/"results/sabdab_temporal_sequence_groups.json"
    inner_split_path = ROOT/"results/asep_inner_antigen_split.json"
    budget_path = ROOT/"results/mpnn_surface_long_budget_protocol.json"
    short_path = ROOT/"results/external_development_mpnn_3seed.json"
    split = json.loads(split_path.read_text())
    inner_split = json.loads(inner_split_path.read_text())["split"]
    budget = json.loads(budget_path.read_text())
    if split["source_sha256"]["sequence_groups"] != digest(groups_path):
        raise ValueError("Exact sequence groups differ from the frozen assignment")
    if budget["confirmation_evaluated"] is not False or budget["epochs"] != 24:
        raise ValueError("Expected a development-only24epoch budget protocol")
    if any(digest(ROOT/source) != sha for source, sha in budget["sources"].items()):
        raise ValueError("Long-budget model or training sources changed")
    short = json.loads(short_path.read_text())
    if short["external_confirmation_evaluated"] is not False or short["complete"] is not True:
        raise ValueError("Twelve-epoch reference must be complete development evidence")
    short_runs = {(run["variant"], run["seed"]): run for run in short["runs"]}
    paths = [ROOT/f"results/mpnn_surface_long_{seed}.json" for seed in SEEDS]
    normalized = dict(protocol="Normalized completed matched24epoch ProteinMPNN DEVELOPMENT arms; no confirmation",
        external_confirmation_evaluated=False, complete=True, inference_ids=split["split"]["dev"],
        external_split_sha256=digest(split_path), runs=[], sources={})
    identities, feature_hashes, signatures, prefix_checks = set(), set(), set(), []
    current_feature_hash = digest(ROOT/"data/processed/mpnn_inner_development.pt")
    current_inner_hash = digest(ROOT/"data/processed/asep_surface.pt")
    current_external_hash = digest(ROOT/"data/processed/sabdab_temporal_surface.pt")
    for path in paths:
        artifact = json.loads(path.read_text())
        config = artifact["config"]
        expected = {(variant, seed) for variant in config["variants"] for seed in config["seeds"]}
        actual = [(run["variant"], run["seed"]) for run in artifact["runs"]]
        if not artifact["complete"] or set(actual) != expected or len(actual) != len(expected):
            raise ValueError("Partial or duplicated24epoch experiment grid")
        if config["epochs"] != 24 or artifact["threads"] != 1 or artifact["external_confirmation_evaluated"] is not False:
            raise ValueError("Only matched one-thread24epoch development runs accepted")
        signatures.add(tuple(config[name] for name in ("epochs", "dim", "lr", "weight_decay", "batch_size", "eval_every")))
        if artifact["split"] != inner_split or artifact["split_sha256"] != digest(inner_split_path):
            raise ValueError("Inner training/validation split differs")
        if artifact["dataset_cache_sha256"] != current_inner_hash:
            raise ValueError("Inner surface cache differs")
        if artifact["external_split_sha256"] != normalized["external_split_sha256"] or artifact["external_cache_sha256"] != current_external_hash:
            raise ValueError("External development cache or split differs")
        if artifact["feature_cache_sha256"] != current_feature_hash or current_feature_hash != budget["feature_cache_sha256"]:
            raise ValueError("Frozen structural features differ")
        if any(digest(ROOT/source) != sha for source, sha in artifact["hashes"].items()):
            raise ValueError("Frozen experiment source changed")
        normalized["sources"][str(path)] = digest(path)
        normalized["external_cache_sha256"] = current_external_hash
        feature_hashes.add(artifact["feature_cache_sha256"])
        for run in artifact["runs"]:
            identity = run["variant"], run["seed"]
            if identity in identities or digest(ROOT/run["checkpoint"]) != run["checkpoint_sha256"]:
                raise ValueError("Duplicated identity or changed selected checkpoint")
            if any(key in run for key in ("test", "confirmation", "external_confirmation")):
                raise ValueError("Confirmation predictions cannot enter this report")
            best = max(run["history"], key=lambda row: row["val_ap"])
            if run["best_epoch"] != best["epoch"] or not np.isclose(run["val"]["ap"], best["val_ap"], atol=1e-12, rtol=0):
                raise ValueError("Selected checkpoint does not maximize its recorded INNER validation AP")
            prefix = [row for row in run["history"] if row["epoch"] <= 12]
            prefix_checks.append(dict(variant=run["variant"], seed=run["seed"],
                full_recorded_history_through12_bitwise_equal=prefix == short_runs[identity]["history"],
                selected_inner_ap_12=short_runs[identity]["val"]["ap"],
                selected_inner_ap_24=run["val"]["ap"], best_epoch_24=run["best_epoch"]))
            identities.add(identity)
            normalized["runs"].append(dict(family="mpnn", **run))
    if identities != {(variant, seed) for variant in VARIANTS for seed in SEEDS} or len(signatures) != 1 or len(feature_hashes) != 1:
        raise ValueError("Incompatible features/configuration or incomplete three-seed matrix")
    groups = json.loads(groups_path.read_text())["groups"]
    result = summarize([normalized], split, groups, "mpnn", list(VARIANTS), list(SEEDS))
    for control in ("capacity", "random"):
        contrast = summarize([normalized], split, groups, "mpnn", [control, "pretrained"], list(SEEDS), baseline=control)
        result["paired_comparisons"].update(contrast["paired_comparisons"])
    result["training_budget_epochs"] = 24
    result["parameter_counts"] = {variant: next(run["params"] for run in normalized["runs"] if run["variant"] == variant) for variant in VARIANTS}
    inner = {}
    for variant in VARIANTS:
        long_values = {str(seed): next(run["val"]["ap"] for run in normalized["runs"] if run["variant"] == variant and run["seed"] == seed) for seed in SEEDS}
        short_values = {str(seed): short_runs[variant, seed]["val"]["ap"] for seed in SEEDS}
        inner[variant] = dict(mean_best_ap_24=float(np.mean(list(long_values.values()))),
            mean_best_ap_12=float(np.mean(list(short_values.values()))), per_seed_24=long_values, per_seed_12=short_values,
            mean_inner_ap_change_24_minus_12=float(np.mean([long_values[str(seed)]-short_values[str(seed)] for seed in SEEDS])))
    result["inner_validation"] = dict(complexes=len(inner_split["val"]), variants=inner,
        trajectory_prefix_checks=prefix_checks,
        all_recorded12epoch_prefixes_bitwise_equal=all(row["full_recorded_history_through12_bitwise_equal"] for row in prefix_checks),
        selection_scope="Checkpoint and training-budget decisions may use INNER253validation only. External DEV metrics below are exploratory and are not used for this selection.")
    result["provenance"] = dict(input_artifact_sha256=normalized["sources"],
        groups_sha256=digest(groups_path), external_split_sha256=digest(split_path), inner_split_sha256=digest(inner_split_path),
        budget_protocol_sha256=digest(budget_path), reference12_artifact_sha256=digest(short_path),
        feature_cache_sha256=current_feature_hash, dataset_cache_sha256=current_inner_hash,
        normalizer_sha256=digest(__file__), summary_utility_sha256=digest(ROOT/"src/gnn_extensions/development_summary.py"))
    normalized_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_path.write_text(json.dumps(normalized, indent=2, allow_nan=False), encoding="utf8")
    result["provenance"]["normalized_artifact_sha256"] = digest(normalized_path)
    summary_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({key: result[key] for key in ("mean_ap", "paired_comparisons", "inner_validation")}, indent=2))


if __name__ == "__main__":
    main()
