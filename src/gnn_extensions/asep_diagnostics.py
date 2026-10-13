"""Descriptive subgroup analysis of already recorded confirmation predictions.

No model is constructed, loaded or called. Scores are recomputed from saved
probabilities only. Surface ownership defines geometric coverage; antigen size
uses a median determined exclusively from recorded training IDs. These analyses
are exploratory descriptions, not new confirmatory hypotheses or causal tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

GROUPS = ("all", "owns_sampled_surface", "no_sampled_surface", "small_antigen", "large_antigen")
DEFAULT_COMPARISONS = (("graph_fusion", "baseline"), ("graph_fusion", "fusion_mlp"),
                       ("coupled_graph", "baseline"), ("coupled_graph", "coupled_capacity"))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def subset_scores(truth, probability, owner, size_cutoff: float) -> dict:
    """One complex's conditional AP; empty/no-positive subsets return None."""
    truth, probability = np.asarray(truth), np.asarray(probability, dtype=float)
    if truth.ndim != 1 or probability.shape != truth.shape:
        raise ValueError("Recorded truth and probability vectors must align")
    if not np.isin(truth, [0, 1]).all() or not np.isfinite(probability).all():
        raise ValueError("Invalid binary targets or nonfinite saved probabilities")
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("Saved probabilities lie outside [0,1]")
    owner = np.asarray(owner, dtype=np.int64)
    if owner.size and ((owner < 0).any() or (owner >= len(truth)).any()):
        raise ValueError("Surface owners lie outside the recorded residue vector")
    sampled = np.zeros(len(truth), dtype=bool)
    sampled[owner] = True
    masks = {"all": np.ones(len(truth), dtype=bool), "owns_sampled_surface": sampled,
             "no_sampled_surface": ~sampled,
             "small_antigen": np.full(len(truth), len(truth) <= size_cutoff),
             "large_antigen": np.full(len(truth), len(truth) > size_cutoff)}
    output = {}
    for name, mask in masks.items():
        count, positive = int(mask.sum()), int(truth[mask].sum())
        output[name] = {"residues": count, "positive_residues": positive,
                        "prevalence": positive / count if count else None,
                        "ap": float(average_precision_score(truth[mask], probability[mask])) if positive else None,
                        "omission": "empty" if count == 0 else ("no_positives" if positive == 0 else None)}
    return output


def summarize_variant(records: list[dict]) -> dict:
    result = {}
    for group in GROUPS:
        per_seed, complex_metadata = [], {}
        for record in records:
            rows = {identifier: scores[group] for identifier, scores in record["scores"].items()}
            eligible = [row["ap"] for row in rows.values() if row["ap"] is not None]
            per_seed.append({"seed": record["seed"], "macro_ap": float(np.mean(eligible)) if eligible else None,
                             "eligible_complexes": len(eligible),
                             "omitted_empty_complexes": sum(row["omission"] == "empty" for row in rows.values()),
                             "omitted_no_positive_complexes": sum(row["omission"] == "no_positives" for row in rows.values())})
            for identifier, row in rows.items():
                meta = {key: value for key, value in row.items() if key != "ap"}
                if identifier in complex_metadata and complex_metadata[identifier] != meta:
                    raise ValueError("Subgroup membership or truth differs between seeds")
                complex_metadata[identifier] = meta
        values = [row["macro_ap"] for row in per_seed if row["macro_ap"] is not None]
        eligible_ids = [identifier for identifier, row in complex_metadata.items() if row["omission"] is None]
        total_residues = sum(complex_metadata[identifier]["residues"] for identifier in eligible_ids)
        total_positives = sum(complex_metadata[identifier]["positive_residues"] for identifier in eligible_ids)
        result[group] = {"mean_seed_macro_ap": float(np.mean(values)) if values else None,
                         "std_across_seeds": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                         "seeds": len(values), "per_seed": per_seed,
                         "eligible_unique_complexes": len(eligible_ids),
                         "eligible_residues": total_residues, "eligible_positive_residues": total_positives,
                         "eligible_pooled_prevalence": total_positives / total_residues if total_residues else None,
                         "omitted_empty_ids": [i for i, row in complex_metadata.items() if row["omission"] == "empty"],
                         "omitted_no_positive_ids": [i for i, row in complex_metadata.items() if row["omission"] == "no_positives"]}
    return result


def paired_changes(candidate: list[dict], reference: list[dict]) -> dict:
    by_c = {row["seed"]: row for row in candidate}
    by_r = {row["seed"]: row for row in reference}
    shared_seeds = sorted(by_c.keys() & by_r.keys())
    output = {}
    for group in GROUPS:
        per_seed, per_complex = [], {}
        for seed in shared_seeds:
            c, r = by_c[seed]["scores"], by_r[seed]["scores"]
            ids = sorted(i for i in c.keys() & r.keys() if c[i][group]["ap"] is not None and r[i][group]["ap"] is not None)
            if not ids:
                continue
            deltas = [c[i][group]["ap"] - r[i][group]["ap"] for i in ids]
            per_seed.append({"seed": seed, "paired_complexes": len(ids),
                             "candidate_macro_ap": float(np.mean([c[i][group]["ap"] for i in ids])),
                             "reference_macro_ap": float(np.mean([r[i][group]["ap"] for i in ids])),
                             "delta": float(np.mean(deltas))})
            for identifier, delta in zip(ids, deltas):
                per_complex.setdefault(identifier, []).append(delta)
        means = [float(np.mean(values)) for values in per_complex.values()]
        output[group] = {"mean_paired_delta": float(np.mean([row["delta"] for row in per_seed])) if per_seed else None,
                         "paired_seeds": len(per_seed), "paired_unique_complexes": len(means),
                         "fraction_complexes_improved_after_seed_averaging": float(np.mean(np.asarray(means) > 0)) if means else None,
                         "per_seed": per_seed, "per_complex_mean_delta": {i: float(np.mean(v)) for i, v in per_complex.items()}}
    return output


def analyze(run_paths: list[Path], cache_path: Path, output_path: Path,
            comparisons=DEFAULT_COMPARISONS) -> dict:
    sources = [json.loads(path.read_text()) for path in run_paths]
    for source in sources:
        config = source["config"]
        if config.get("phase") != "confirm":
            raise ValueError("Analyze recorded confirmation runs only")
        expected = {(variant, seed) for variant in config["variants"] for seed in config["seeds"]}
        actual = {(run["variant"], run["seed"]) for run in source["runs"]}
        if expected != actual or len(actual) != len(source["runs"]):
            raise ValueError("Confirmation file is incomplete or has duplicate runs")
    bundle = torch.load(cache_path, weights_only=False, map_location="cpu")
    samples = {sample["id"]: sample for sample in bundle["samples"]}
    recorded_train = sources[0]["split"]["train"]
    if any(set(source["split"]["train"]) != set(recorded_train) for source in sources):
        raise ValueError("All input runs must share the same recorded training cohort")
    training_ids = [identifier for identifier in recorded_train if identifier in samples]
    if not training_ids:
        raise ValueError("No recorded training IDs align with the surface cache")
    cutoff = float(np.median([len(samples[identifier]["x_g"]) for identifier in training_ids]))
    records, seen = [], set()
    secondary = {}
    for source in sources:
        for run in source["runs"]:
            variant, seed = run["variant"], run["seed"]
            if (variant, seed) in seen:
                raise ValueError(f"Duplicate variant/seed across input files: {variant}/{seed}")
            seen.add((variant, seed))
            scores, unmatched = {}, []
            rows = run["test"]["per_complex"]
            if len({row["id"] for row in rows}) != len(rows):
                raise ValueError("Duplicate test complex in recorded predictions")
            if set(row["id"] for row in rows) != set(source["split"]["test"]):
                raise ValueError("Recorded test predictions do not cover the declared test cohort")
            for row in rows:
                identifier = row["id"]
                if identifier not in samples:
                    unmatched.append(identifier)
                    continue
                sample = samples[identifier]
                if identifier not in bundle["split"]["test"]:
                    raise ValueError("Recorded test example belongs to another surface-cache split")
                if not np.array_equal(np.asarray(row["y"]), sample["labels"]["y_g"].numpy()):
                    raise ValueError(f"Recorded truth differs from surface-cache node order: {identifier}")
                scores[identifier] = subset_scores(row["y"], row["p"], sample["ag_surface"]["owner"].numpy(), cutoff)
                if row.get("ap") is not None and not np.isclose(scores[identifier]["all"]["ap"], row["ap"], atol=1e-12):
                    raise ValueError(f"Recomputed full-complex AP disagrees: {identifier}")
            records.append({"variant": variant, "seed": seed, "scores": scores,
                            "recorded_test_complexes": len(rows), "aligned_test_complexes": len(scores),
                            "omitted_no_surface_cache_ids": unmatched})
            for name in ("test_unseen_exact_antigen", "test_excluding_prior_pilot_PDBs"):
                if name in run:
                    secondary.setdefault(variant, {}).setdefault(name, []).append(
                        {"seed": seed, "ap": run[name]["ap"], "complexes": len(run[name]["per_complex"])})
    variants = {variant: [row for row in records if row["variant"] == variant]
                for variant in sorted({row["variant"] for row in records})}
    result = {"protocol": "Post hoc descriptive AP from saved confirmation probabilities; no fitting or model calls",
              "source_sha256": {str(path.resolve()): sha256(path) for path in run_paths},
              "surface_cache_sha256": sha256(cache_path),
              "training_size_cutoff": {"median_antigen_nodes": cutoff, "small_rule": "node_count <= training median",
                                       "large_rule": "node_count > training median", "aligned_training_complexes": len(training_ids),
                                       "recorded_training_complexes": len(recorded_train)},
              "scope": [{key: value for key, value in row.items() if key != "scores"} for row in records],
              "variants": {variant: summarize_variant(rows) for variant, rows in variants.items()},
              "paired_changes": {f"{candidate}_minus_{reference}": paired_changes(variants[candidate], variants[reference])
                                 for candidate, reference in comparisons if candidate in variants and reference in variants},
              "recorded_secondary_metrics": {variant: {name: {"mean_seed_macro_ap": float(np.mean([row["ap"] for row in rows])),
                                                              "per_seed": rows} for name, rows in fields.items()}
                                             for variant, fields in secondary.items()},
              "caveats": ["Scores are macro AP within each eligible complex subset, then averaged over training seeds.",
                          "Empty subsets and subsets without positives are omitted explicitly. All-positive subsets remain eligible.",
                          "Ownership groups have different prevalence and eligibility; compare model changes within a group rather than AP across groups.",
                          "These post hoc subgroup patterns do not establish a causal mechanism or correct for multiple exploratory comparisons.",
                          "Surface ownership reflects this sparse approximate surface cache; conclusions need verification with the full surface pipeline.",
                          "Recorded secondary metrics retain the source run's cohort; ownership/size diagnostics use only IDs aligned with the surface cache."]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2))
    print("saved", output_path, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/processed/asep_surface.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/asep_surface_diagnostics.json"))
    parser.add_argument("--comparisons", nargs="*", help="Optional candidate:reference pairs")
    args = parser.parse_args()
    torch.set_num_threads(2)
    comparisons = DEFAULT_COMPARISONS if args.comparisons is None else [tuple(value.split(":")) for value in args.comparisons]
    if any(len(pair) != 2 for pair in comparisons):
        parser.error("Comparisons must have the form candidate:reference")
    analyze(args.runs, args.cache, args.output, comparisons)
