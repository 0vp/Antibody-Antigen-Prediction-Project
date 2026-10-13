"""Summarize external DEVELOPMENT artifacts with explicit sequence clusters.

This utility neither loads models/dataset labels nor accepts confirmation
predictions. Intervals describe development data after adaptive model selection;
they are not independent confirmation intervals or multiplicity corrections.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(artifacts, split, groups, family, variants, seeds, baseline="baseline", draws=10000):
    if baseline not in variants or len(set(variants)) != len(variants) or len(set(seeds)) != len(seeds):
        raise ValueError("Unique variants/seeds and an included baseline are required")
    if not variants or not seeds or draws < 100:
        raise ValueError("Nonempty experiment grid and at least100 bootstrap draws required")
    expected_ids = split["split"]["dev"]
    retired = set(split["split"]["test"])
    if len(set(expected_ids)) != len(expected_ids) or retired.intersection(expected_ids):
        raise ValueError("Malformed external development/confirmation assignment")
    if any(identifier not in groups for identifier in expected_ids):
        raise ValueError("Every external development ID needs an explicit exact-sequence group")
    selected = {}
    cohort_identity = None
    expected_grid = {(variant, seed) for variant in variants for seed in seeds}
    for artifact in artifacts:
        if artifact.get("external_confirmation_evaluated") is not False or artifact.get("complete") is not True:
            raise ValueError("Only completed development-only prediction artifacts are accepted")
        if artifact["inference_ids"] != expected_ids:
            raise ValueError("Artifact inference IDs differ from the frozen development cohort")
        identity = (artifact["external_cache_sha256"], artifact["external_split_sha256"])
        if cohort_identity is None:
            cohort_identity = identity
        elif identity != cohort_identity:
            raise ValueError("Development artifacts use different external cache/split hashes")
        for run in artifact["runs"]:
            if run["family"] != family:
                continue
            key = run["variant"], run["seed"]
            if key not in expected_grid:
                continue
            if key in selected:
                raise ValueError("Duplicate selected variant/seed development run")
            if any(name in run for name in ("test", "external_confirmation", "confirmation")):
                raise ValueError("Confirmation predictions may not enter development summaries")
            rows = run["development"]["per_complex"]
            identifiers = [row["id"] for row in rows]
            if len(set(identifiers)) != len(identifiers) or set(identifiers) != set(expected_ids):
                raise ValueError("Per-complex predictions do not exhaust frozen development IDs")
            values = {row["id"]: row["ap"] for row in rows}
            if any(value is not None and (not np.isfinite(value) or not 0 <= value <= 1)
                   for value in values.values()):
                raise ValueError("Invalid per-complex AP")
            selected[key] = values
    if set(selected) != expected_grid:
        raise ValueError("Missing selected variant/seed development runs")
    valid_ids = [identifier for identifier in expected_ids
                 if all(values[identifier] is not None for values in selected.values())]
    # A degenerate target must be excluded identically for every model, rather
    # than silently selecting different comparison populations per variant.
    if any(any(values[identifier] is not None for values in selected.values())
           for identifier in set(expected_ids)-set(valid_ids)):
        raise ValueError("Models disagree on the set of evaluable AP examples")
    if not valid_ids:
        raise ValueError("No evaluable development AP examples")
    means, per_seed = {}, {}
    for variant in variants:
        means[variant] = np.array([np.mean([selected[variant, seed][identifier] for seed in seeds])
                                  for identifier in valid_ids])
        per_seed[variant] = {str(seed): float(np.mean([selected[variant, seed][identifier] for identifier in valid_ids]))
                             for seed in seeds}
    clusters = {}
    for index, identifier in enumerate(valid_ids):
        clusters.setdefault(groups[identifier], []).append(index)
    clusters = list(clusters.values())
    if len(clusters) < 2:
        raise ValueError("At least two explicit exact-sequence clusters required for a bootstrap")
    rng = np.random.default_rng(1904)
    sampled = rng.integers(len(clusters), size=(draws, len(clusters)))
    counts = np.array([len(indices) for indices in clusters])
    comparisons = {}
    for variant in variants:
        if variant == baseline:
            continue
        difference = means[variant]-means[baseline]
        sums = np.array([difference[indices].sum() for indices in clusters])
        bootstrap = sums[sampled].sum(axis=1)/counts[sampled].sum(axis=1)
        comparisons[f"{variant}_minus_{baseline}"] = dict(
            delta=float(difference.mean()), ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
            seed_deltas={str(seed): per_seed[variant][str(seed)]-per_seed[baseline][str(seed)] for seed in seeds})
    return dict(protocol="Exploratory external-development summary after model selection; not untouched confirmation",
                family=family, variants=variants, seeds=seeds, baseline=baseline,
                development_complexes=len(expected_ids), evaluable_complexes=len(valid_ids),
                exact_antigen_sequence_clusters=len(clusters), external_confirmation_evaluated=False,
                mean_ap={variant: float(value.mean()) for variant, value in means.items()},
                per_seed_ap=per_seed, paired_comparisons=comparisons,
                method=f"Average seed AP within each complex; paired differences; resample explicit exact-full-antigen sequence clusters with replacement{draws}times(seed1904), retaining member complexes and macro-complex weighting",
                bootstrap_draws=draws,
                limitations=["Development results informed subsequent selection and are optimistic estimates.",
                             "Intervals resample antigen groups after averaging seeds; they do not include seed estimation uncertainty.",
                             "Exact identity groups do not establish homology independence.",
                             "No adaptive-search or multiple-comparison correction is claimed."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    parser.add_argument("--family", default="geometry")
    parser.add_argument("--variants", nargs="+", default=["baseline", "geometry_control", "geometry_graph"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--split", type=Path, default=ROOT/"results/sabdab_temporal_split.json")
    parser.add_argument("--groups", type=Path, default=ROOT/"results/sabdab_temporal_sequence_groups.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite a saved development summary")
    artifacts = [json.loads(path.read_text(encoding="utf8")) for path in args.artifacts]
    frozen_split = json.loads(args.split.read_text(encoding="utf8"))
    if any(artifact["external_split_sha256"] != digest(args.split) for artifact in artifacts):
        raise ValueError("Development artifact does not match this frozen split file")
    if frozen_split["source_sha256"]["sequence_groups"] != digest(args.groups):
        raise ValueError("Exact sequence groups differ from the frozen external assignment")
    result = summarize(artifacts, frozen_split, json.loads(args.groups.read_text(encoding="utf8"))["groups"],
                       args.family, args.variants, args.seeds, args.baseline, args.draws)
    result["provenance"] = dict(artifact_sha256={str(path): digest(path) for path in args.artifacts},
                                split_sha256=digest(args.split), groups_sha256=digest(args.groups),
                                script_sha256=digest(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({key: result[key] for key in ("mean_ap", "per_seed_ap", "paired_comparisons", "exact_antigen_sequence_clusters")}, indent=2))


if __name__ == "__main__":
    main()
