"""Analysis of a complete, frozen external-confirmation matrix; no model fitting.

The primary AP contrast averages three selected seeds within each complex, then
resamples whole exact-antigen clusters. These cluster intervals quantify cohort
sampling variation, not uncertainty from training new models or model selection.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

METRICS = ("ap", "auc", "f1", "mcc", "prevalence")


def metric_row(identifier, truth, probabilities, threshold):
    y, p = np.asarray(truth), np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Nonempty aligned one-dimensional labels/probabilities required")
    if not np.all((y == 0) | (y == 1)) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Binary labels and finite probabilities in [0,1] required")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("A fixed finite threshold in [0,1] is required")
    y = y.astype(np.int64)
    row = dict(id=identifier,
               ap=float(average_precision_score(y, p)) if y.sum() else None,
               auc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
               f1=float(f1_score(y, p >= threshold, zero_division=0)),
               mcc=float(matthews_corrcoef(y, p >= threshold)), prevalence=float(y.mean()),
               y=y.tolist(), p=p.tolist())
    return row


def aggregate_rows(rows):
    return {metric: (float(np.mean(values)) if values else None)
            for metric in METRICS
            for values in [[row[metric] for row in rows if row[metric] is not None]]}


def _same_number(left, right):
    return left is None and right is None or (left is not None and right is not None
        and math.isfinite(left) and math.isfinite(right) and abs(left-right) <= 1e-12)


def validate_result(protocol, result, split, expected_protocol_sha256):
    if result.get("complete") is not True or result.get("confirmation_evaluated") is not True:
        raise ValueError("Only a completed confirmation result may be analyzed")
    if (result.get("protocol_sha256") != expected_protocol_sha256 or result.get("torch_threads") != 1
            or result.get("source_sha256") != protocol["sources"]
            or result.get("data_cache_sha256") != protocol["data_cache"]["sha256"]
            or result.get("split_sha256") != protocol["split"]["sha256"]
            or result.get("feature_cache_sha256") != {name: value["sha256"] for name, value in protocol["feature_caches"].items()}):
        raise ValueError("Confirmation evidence provenance differs from the frozen protocol")
    expected_ids = protocol["confirmation_ids"]
    if result.get("inference_ids") != expected_ids or expected_ids != split["split"]["test"]:
        raise ValueError("Confirmation IDs/order differ from the frozen split")
    if set(expected_ids) & set(split["split"]["dev"]):
        raise ValueError("Development IDs may not enter confirmation analysis")
    names = [variant["name"] for variant in protocol["variants"]]
    expected = {(name, seed) for name in names for seed in protocol["seeds"]}
    observed = [(run["variant"], run["seed"]) for run in result["runs"]]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("Confirmation result has an incomplete/duplicated variant-by-seed grid")
    declared = {(run["variant"], run["seed"]): run for run in protocol["runs"]}
    families = {variant["name"]: variant["family"] for variant in protocol["variants"]}
    shared_truth = {}
    for run in result["runs"]:
        selected = declared[(run["variant"], run["seed"])]
        if (run["checkpoint_sha256"] != selected["checkpoint"]["sha256"] or run["threshold"] != selected["threshold"]
                or run["params"] != selected["params"] or run["family"] != families[run["variant"]]):
            raise ValueError("Analyzed checkpoint/threshold differs from the frozen selection")
        rows = run["per_complex"]
        if [row["id"] for row in rows] != expected_ids:
            raise ValueError("Every model must retain every ordered confirmation complex exactly once")
        for row in rows:
            recomputed = metric_row(row["id"], row["y"], row["p"], run["threshold"])
            if any(not _same_number(row[key], recomputed[key]) for key in METRICS):
                raise ValueError("Stored metrics differ from saved probabilities/labels")
            previous = shared_truth.setdefault(row["id"], row["y"])
            if previous != row["y"]:
                raise ValueError("Confirmation labels differ across models/seeds")
        macro = aggregate_rows(rows)
        if any(not _same_number(run["metrics"][key], macro[key]) for key in METRICS):
            raise ValueError("Stored macro metrics differ from per-complex rows")
    return {run["variant"]: {seed: next(row for row in result["runs"]
                                       if row["variant"] == run["variant"] and row["seed"] == seed)
                             for seed in protocol["seeds"]}
            for run in result["runs"]}


def cluster_interval(deltas, ids, groups, draws, seed, alpha, family_size):
    """Resample all declared clusters; undefined AP contributes no numerator/count."""
    cluster_ids = sorted({groups[identifier] for identifier in ids})
    positions = {group: index for index, group in enumerate(cluster_ids)}
    totals, counts = np.zeros(len(cluster_ids)), np.zeros(len(cluster_ids))
    for identifier in ids:
        if deltas[identifier] is not None:
            index = positions[groups[identifier]]
            totals[index] += deltas[identifier]
            counts[index] += 1
    if not counts.sum():
        raise ValueError("No defined AP values for the frozen confirmation contrast")
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(cluster_ids), size=(draws, len(cluster_ids)))
    denominator = counts[indices].sum(1)
    while np.any(denominator == 0):
        missing = denominator == 0
        indices[missing] = rng.integers(len(cluster_ids), size=(int(missing.sum()), len(cluster_ids)))
        denominator = counts[indices].sum(1)
    values = totals[indices].sum(1)/denominator
    return dict(delta=float(totals.sum()/counts.sum()),
                ci95=np.quantile(values, [alpha/2, 1-alpha/2]).tolist(),
                ci_family=np.quantile(values, [alpha/(2*family_size), 1-alpha/(2*family_size)]).tolist(),
                nominal_confidence=1-alpha, family_marginal_confidence=1-alpha/family_size,
                sequence_clusters_total=len(cluster_ids), sequence_clusters_with_defined_metric=int((counts > 0).sum()),
                complexes_with_defined_metric=int(counts.sum()), bootstrap_draws=draws, bootstrap_seed=seed)


def analyze(protocol, result, split, expected_protocol_sha256):
    matrix = validate_result(protocol, result, split, expected_protocol_sha256)
    seeds, ids, settings = protocol["seeds"], protocol["confirmation_ids"], protocol["analysis"]
    groups = split["all_id_to_group"]
    variants = {}
    complex_means = {}
    for name, byseed in matrix.items():
        macro = {metric: [byseed[seed]["metrics"][metric] for seed in seeds] for metric in METRICS}
        variants[name] = dict(params=byseed[seeds[0]]["params"],
            per_seed={str(seed): byseed[seed]["metrics"] for seed in seeds},
            summary={metric: dict(mean=float(np.mean(values)) if all(value is not None for value in values) else None,
                                 seed_sd=float(np.std(values, ddof=1)) if all(value is not None for value in values) else None)
                     for metric, values in macro.items()})
        rows = [{row["id"]: row for row in byseed[seed]["per_complex"]} for seed in seeds]
        complex_means[name] = {identifier: (None if rows[0][identifier]["ap"] is None
                                else float(np.mean([values[identifier]["ap"] for values in rows]))) for identifier in ids}
    contrasts = {}
    family_size = len(protocol["contrasts"])
    for contrast in protocol["contrasts"]:
        candidate, reference = contrast["candidate"], contrast["reference"]
        deltas = {identifier: (None if complex_means[candidate][identifier] is None
                    else complex_means[candidate][identifier]-complex_means[reference][identifier]) for identifier in ids}
        estimate = cluster_interval(deltas, ids, groups, settings["bootstrap_draws"], settings["bootstrap_seed"],
                                    settings["alpha"], family_size)
        seed_deltas = {str(seed): matrix[candidate][seed]["metrics"]["ap"]-matrix[reference][seed]["metrics"]["ap"] for seed in seeds}
        practical = settings["practical_delta"]
        estimate.update(candidate=candidate, reference=reference, per_seed_delta=seed_deltas,
                        seed_delta_sd=float(np.std(list(seed_deltas.values()), ddof=1)),
                        practical_delta_reference=practical,
                        point_delta_at_least_practical_reference=estimate["delta"] >= practical,
                        nominal_interval_above_zero=estimate["ci95"][0] > 0,
                        family_interval_above_zero=estimate["ci_family"][0] > 0,
                        family_interval_above_practical_reference=estimate["ci_family"][0] > practical)
        contrasts[contrast["name"]] = estimate
    return dict(protocol="Frozen external confirmation analysis; no fitting, selection or threshold adjustment",
                protocol_sha256=result["protocol_sha256"], confirmation_complexes=len(ids),
                sequence_clusters=len({groups[identifier] for identifier in ids}), seeds=seeds,
                variants=variants, contrasts=contrasts,
                per_complex_seed_mean_ap=complex_means,
                notes=["The three selected seed metrics are averaged within each complex before cluster resampling.",
                       "Whole exact-antigen-sequence clusters are sampled with replacement; complexes retain equal macro weight.",
                       "Zero-positive complexes retain rows but have undefined AP; only defined AP contributes to means.",
                       "Nominal intervals use alpha; family marginal intervals use Bonferroni alpha divided by the predeclared contrast count.",
                       "Cluster intervals quantify cohort sampling variation and do not include training/model-selection uncertainty.",
                       "Exact sequence grouping and temporal release filtering do not establish antigen-homology independence.",
                       "The +0.02 AP practical reference is reported separately from statistical interval bounds."])
