"""Descriptive saved-DEV prediction and label-free TRAIN packing diagnostics.

No task model is loaded or called. External confirmation is filtered out before
any example analysis. Ownership groups are fixed by geometric sampling, and
bootstrap intervals resample exact antigen sequences with training seeds fixed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score

from .asep_surface_data import observed_to_seqres
from .data import residues
from .external_development import development_samples
from .inner_split import digest
from .mpnn_features import backbone_array

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("all", "owns_sampled_surface", "no_sampled_surface")
VARIANTS = ("baseline", "capacity", "random", "pretrained")
SEEDS = (7, 17, 27)


def scores(truth, probability, owner):
    truth, probability = np.asarray(truth), np.asarray(probability, dtype=float)
    if truth.ndim != 1 or probability.shape != truth.shape or not np.isin(truth, [0, 1]).all():
        raise ValueError("Binary labels and recorded probabilities must align")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Invalid saved probabilities")
    owner = np.asarray(owner, dtype=np.int64)
    if owner.size and ((owner < 0) | (owner >= len(truth))).any():
        raise ValueError("Surface owner outside antigen node vector")
    sampled = np.zeros(len(truth), dtype=bool)
    sampled[owner] = True
    result = {}
    for group, mask in zip(GROUPS, (np.ones(len(truth), dtype=bool), sampled, ~sampled)):
        count, positives = int(mask.sum()), int(truth[mask].sum())
        result[group] = dict(residues=count, positives=positives,
            prevalence=positives/count if count else None,
            omission="empty" if not count else ("no_positives" if not positives else None),
            ap=float(average_precision_score(truth[mask], probability[mask])) if positives else None)
    return result


def clustered_interval(values, groups, bootstrap_samples, seed):
    if not values:
        return dict(delta=None, ci95=None, complexes=0, exact_sequence_clusters=0)
    identifiers = sorted(values)
    clusters = sorted({groups[identifier] for identifier in identifiers})
    sums = np.asarray([sum(values[i] for i in identifiers if groups[i] == cluster) for cluster in clusters])
    counts = np.asarray([sum(groups[i] == cluster for i in identifiers) for cluster in clusters])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(clusters), size=(bootstrap_samples, len(clusters)))
    distribution = sums[draw].sum(1)/counts[draw].sum(1)
    return dict(delta=float(np.mean(list(values.values()))), ci95=np.quantile(distribution, [.025, .975]).tolist(),
                complexes=len(identifiers), exact_sequence_clusters=len(clusters),
                positive_delta_complex_fraction=float(np.mean(np.asarray(list(values.values())) > 0)))


def fixture_check():
    result = scores([1, 0, 1, 0], [.9, .1, .2, .8], [0, 1, 1])
    assert result["owns_sampled_surface"]["ap"] == 1.
    assert result["no_sampled_surface"]["ap"] == .5
    assert result["owns_sampled_surface"]["residues"] == 2
    assert scores([0, 1], [.2, .8], [0])["owns_sampled_surface"]["omission"] == "no_positives"
    assert scores([0, 1], [.2, .8], [0, 1])["no_sampled_surface"]["omission"] == "empty"
    interval = clustered_interval({"a": .25, "b": .25, "c": .25}, {"a": "x", "b": "x", "c": "y"}, 100, 1)
    assert interval["ci95"] == [.25, .25]
    return "passed synthetic AP, duplicate-owner, omission and clustered-constant-delta checks"


def development_analysis(predictions, cache, split, groups, bootstrap_samples, bootstrap_seed):
    source = json.loads(predictions.read_text())
    if not source["complete"] or source.get("external_confirmation_evaluated") is not False:
        raise ValueError("Only completed development-only artifacts are accepted")
    frozen = json.loads(split.read_text())
    if source["external_split_sha256"] != digest(split) or source["external_cache_sha256"] != digest(cache):
        raise ValueError("Saved development predictions reference another cache or split")
    development = development_samples(torch.load(cache, weights_only=False, map_location="cpu"), frozen)
    byid = {sample["id"]: sample for sample in development}
    if set(source["inference_ids"]) != set(byid):
        raise ValueError("Saved predictions do not cover precisely the development cohort")
    expected = {(variant, seed) for variant in VARIANTS for seed in SEEDS}
    if len(source["runs"]) != len(expected) or {(r["variant"], r["seed"]) for r in source["runs"]} != expected:
        raise ValueError("The matched four-variant/three-seed grid is incomplete")
    records, metadata = {}, {}
    for run in source["runs"]:
        if "test" in run or "external_confirmation" in run:
            raise ValueError("Confirmation predictions are not accepted")
        rows = run["development"]["per_complex"]
        if len(rows) != len(byid) or {row["id"] for row in rows} != set(byid):
            raise ValueError("Run IDs do not match fixed development examples")
        record = {}
        for row in rows:
            identifier, sample = row["id"], byid[row["id"]]
            if not np.array_equal(row["y"], sample["labels"]["y_g"].numpy()):
                raise ValueError("Saved labels and cached antigen node order differ")
            result = scores(row["y"], row["p"], sample["ag_surface"]["owner"].numpy())
            if not np.isclose(result["all"]["ap"], row["ap"], atol=1e-12):
                raise ValueError("Full-complex AP recomputation disagrees")
            fixed = {group: {k: v for k, v in fields.items() if k != "ap"} for group, fields in result.items()}
            if identifier in metadata and metadata[identifier] != fixed:
                raise ValueError("Truth or group eligibility changed across arms/seeds")
            metadata[identifier] = fixed
            record[identifier] = result
        records[run["variant"], run["seed"]] = record
    cohort, variants = {}, {}
    for group in GROUPS:
        eligible = [i for i in sorted(byid) if metadata[i][group]["omission"] is None]
        counts = [metadata[i][group] for i in byid]
        cohort[group] = dict(eligible_ids=eligible, eligible_complexes=len(eligible),
            eligible_exact_sequence_clusters=len({groups[i] for i in eligible}),
            omitted_empty_ids=[i for i in sorted(byid) if metadata[i][group]["omission"] == "empty"],
            omitted_no_positive_ids=[i for i in sorted(byid) if metadata[i][group]["omission"] == "no_positives"],
            all_complex_residues=sum(r["residues"] for r in counts),
            all_complex_positive_residues=sum(r["positives"] for r in counts),
            all_complex_pooled_prevalence=sum(r["positives"] for r in counts)/sum(r["residues"] for r in counts),
            eligible_residues=sum(metadata[i][group]["residues"] for i in eligible),
            eligible_positive_residues=sum(metadata[i][group]["positives"] for i in eligible),
            all_positive_eligible_ids=[i for i in eligible if metadata[i][group]["positives"] == metadata[i][group]["residues"]])
    for variant in VARIANTS:
        variants[variant] = {}
        for group in GROUPS:
            eligible = cohort[group]["eligible_ids"]
            per_seed = {str(seed): float(np.mean([records[variant, seed][i][group]["ap"] for i in eligible])) for seed in SEEDS}
            variants[variant][group] = dict(mean_seed_macro_ap=float(np.mean(list(per_seed.values()))),
                std_across_seeds=float(np.std(list(per_seed.values()), ddof=1)), per_seed=per_seed,
                per_complex_seed_mean_ap={i: float(np.mean([records[variant, seed][i][group]["ap"] for seed in SEEDS])) for i in eligible})
    comparisons = {}
    for candidate, control in (("pretrained", "baseline"), ("pretrained", "capacity"), ("pretrained", "random"),
                               ("random", "baseline"), ("capacity", "baseline")):
        contrast = {}
        for group in GROUPS:
            eligible = cohort[group]["eligible_ids"]
            values = {i: variants[candidate][group]["per_complex_seed_mean_ap"][i]-variants[control][group]["per_complex_seed_mean_ap"][i] for i in eligible}
            contrast[group] = clustered_interval(values, groups, bootstrap_samples, bootstrap_seed)
            contrast[group]["per_seed_delta"] = {str(seed): variants[candidate][group]["per_seed"][str(seed)]-variants[control][group]["per_seed"][str(seed)] for seed in SEEDS}
            contrast[group]["per_complex_mean_delta"] = values
        comparisons[f"{candidate}_minus_{control}"] = contrast
    return dict(complexes=len(byid), exact_antigen_clusters=len({groups[i] for i in byid}),
                metadata=metadata, cohort=cohort, variants=variants, paired_comparisons=comparisons)


def training_packing(inner_split, surface_cache):
    train_ids = json.loads(inner_split.read_text())["split"]["train"]
    bundle = torch.load(surface_cache, weights_only=False, map_location="cpu")
    samples = {s["id"]: s for s in bundle["samples"] if s["id"] in set(train_ids)}
    del bundle
    archive = ROOT/"data/raw/asep_archive/asepv1.2.0/structures.tar.gz"
    graph_root = ROOT/"data/raw/asep_curated/asepv1.2.0/asepv1_interim_graphs"
    rows, raw_hashes = [], {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            identifier = Path(member.name).stem
            if not member.isfile() or identifier not in samples:
                continue
            raw_path = graph_root/f"{identifier}.pt"
            raw = torch.load(raw_path, weights_only=False, map_location="cpu")
            (chain, sequence), = raw["seqres"]["ag"].items()
            surface = np.asarray(raw["mapping"]["ag"]["seqres2surf"]).astype(bool)
            with tar.extractfile(member) as stream:
                text = stream.read().decode("utf8")
            structure = PDBParser(QUIET=True).get_structure(identifier, io.StringIO(text))[0]
            observed = residues(structure[chain])
            positions = observed_to_seqres(sequence, observed, surface)
            backbone = backbone_array(observed, positions, len(sequence)).numpy()
            complete = np.isfinite(backbone).all((1, 2))
            observed_ca = np.isfinite(backbone[:, 1]).all(1)
            selected = np.flatnonzero(surface)
            if len(selected) != len(samples[identifier]["x_g"]) or not complete[selected].all():
                raise ValueError("Training selected nodes do not match complete original backbone")
            full_positions = np.flatnonzero(complete)
            k = min(48, len(full_positions))
            _, neighbors = cKDTree(backbone[complete, 1]).query(backbone[selected, 1], k=k, workers=1)
            neighbors = np.asarray(neighbors).reshape(len(selected), k)
            omitted = ~surface[full_positions[neighbors]]
            owner = samples[identifier]["ag_surface"]["owner"].numpy()
            sampled = np.zeros(len(selected), dtype=bool)
            sampled[owner] = True
            by_owner = {}
            for group, mask in (("owns_sampled_surface", sampled), ("no_sampled_surface", ~sampled)):
                group_omitted = omitted[mask]
                by_owner[group] = dict(selected_nodes=int(mask.sum()), neighbor_slots=int(group_omitted.size),
                                      unselected_backbone_neighbor_slots=int(group_omitted.sum()))
            rows.append(dict(id=identifier, full_sequence_nodes=len(sequence), observed_ca_nodes=int(observed_ca.sum()),
                complete_backbone_nodes=int(complete.sum()), selected_surface_nodes=len(selected),
                complete_unselected_backbone_nodes=int((complete & ~surface).sum()),
                missing_ca_nodes=int((~observed_ca).sum()), partial_observed_backbone_nodes=int((observed_ca & ~complete).sum()),
                nodes_owning_sampled_surface=int(sampled.sum()), neighbor_slots=int(omitted.size),
                unselected_backbone_neighbor_slots=int(omitted.sum()),
                selected_nodes_with_unselected_neighbors=int(omitted.any(1).sum()),
                mean_unselected_k48_fraction=float(omitted.mean()), by_surface_ownership=by_owner))
            raw_hashes[identifier] = digest(raw_path)
            if len(rows) % 200 == 0:
                print("TRAIN packing complexes", len(rows), flush=True)
    if {r["id"] for r in rows} != set(train_ids):
        raise ValueError("TRAIN packing cohort incomplete")
    keys = ["full_sequence_nodes", "observed_ca_nodes", "complete_backbone_nodes", "selected_surface_nodes",
            "complete_unselected_backbone_nodes", "missing_ca_nodes", "partial_observed_backbone_nodes",
            "nodes_owning_sampled_surface", "neighbor_slots", "unselected_backbone_neighbor_slots", "selected_nodes_with_unselected_neighbors"]
    totals = {key: sum(row[key] for row in rows) for key in keys}
    totals.update(full_observed_backbone_fraction_omitted=totals["complete_unselected_backbone_nodes"]/totals["complete_backbone_nodes"],
                  selected_nodes_with_unselected_neighbor_fraction=totals["selected_nodes_with_unselected_neighbors"]/totals["selected_surface_nodes"],
                  micro_unselected_k48_neighbor_fraction=totals["unselected_backbone_neighbor_slots"]/totals["neighbor_slots"],
                  macro_unselected_k48_neighbor_fraction=float(np.mean([r["mean_unselected_k48_fraction"] for r in rows])),
                  micro_sampled_surface_owner_fraction=totals["nodes_owning_sampled_surface"]/totals["selected_surface_nodes"])
    groups = {}
    for group in ("owns_sampled_surface", "no_sampled_surface"):
        values = {key: sum(r["by_surface_ownership"][group][key] for r in rows) for key in ("selected_nodes", "neighbor_slots", "unselected_backbone_neighbor_slots")}
        values["micro_unselected_k48_neighbor_fraction"] = values["unselected_backbone_neighbor_slots"]/values["neighbor_slots"]
        groups[group] = values
    return dict(complexes=len(rows), totals=totals, by_surface_ownership=groups,
        neighbor_policy="Nearest min(48,complete backbone count) own-antigen CA nodes including self; Euclidean cKDTree, no antibody or labels. Descriptive topology, not a replay of official topk tie-breaking.",
        interpretation="Complete observed residues omitted by released seqres2surf are available to full-backbone ProteinMPNN but absent from selected-node graph inputs. Full SEQRES also includes missing positions, reported separately.",
        rows=sorted(rows, key=lambda row: row["id"]), raw_graph_sha256=raw_hashes,
        structures_archive_sha256=digest(archive))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT/"results/external_development_mpnn_3seed.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/mpnn_development_coverage_diagnostics.json")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261017)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace diagnostics")
    if args.bootstrap_samples < 100:
        raise ValueError("At least100 bootstrap resamples required")
    torch.set_num_threads(1)
    cache = ROOT/"data/processed/sabdab_temporal_surface.pt"
    split = ROOT/"results/sabdab_temporal_split.json"
    sequence_groups = ROOT/"results/sabdab_temporal_sequence_groups.json"
    groups = json.loads(sequence_groups.read_text())["groups"]
    inner_split = ROOT/"results/asep_inner_antigen_split.json"
    surface_cache = ROOT/"data/processed/asep_surface.pt"
    development = development_analysis(args.predictions, cache, split, groups, args.bootstrap_samples, args.bootstrap_seed)
    packing = training_packing(inner_split, surface_cache)
    sources = [Path(__file__), args.predictions, cache, split, sequence_groups, inner_split, surface_cache,
               ROOT/"src/gnn_extensions/external_development.py", ROOT/"src/gnn_extensions/asep_surface_data.py",
               ROOT/"src/gnn_extensions/mpnn_features.py", ROOT/"src/gnn_extensions/data.py"]
    result = dict(protocol="Post hoc descriptive saved-DEVELOPMENT AP and label-free INNERTRAIN geometry; no task model calls, fitting or confirmation analysis",
        fixture_check=fixture_check(), bootstrap=dict(samples=args.bootstrap_samples, seed=args.bootstrap_seed,
            unit="Exact full-antigen sequence clusters, uniformly resampled with replacement; all eligible member complexes retained. Three training seeds averaged before cluster resampling.",
            interval="Nominal pointwise95% percentile; exploratory and unadjusted; does not integrate training-seed uncertainty or homologous-cluster dependence."),
        development=development, training_packing=packing,
        source_sha256={str(path.relative_to(ROOT)): digest(path) for path in sources},
        limitations=["Ownership denotes actual sampled point owners, not every residue whose geometry can influence a patch or interpolation.",
            "Ownership masks and subset eligibility are fixed across models/seeds. Empty and zero-positive subsets are omitted; all-positive subsets remain eligible.",
            "Subsets have different prevalence and can contain different eligible complexes. Their AP levels cannot be directly compared as task difficulty.",
            "Within-subset model changes are descriptive. No full-versus-surface-backbone ablation is run, so packing counts cannot establish the causal source of any prediction gain.",
            "All41 development examples have been used for exploratory candidate analysis;102 frozen confirmation examples are not accessed here.",
            "Model selection, thresholds, sources and running fits are unchanged by this diagnostic."])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
