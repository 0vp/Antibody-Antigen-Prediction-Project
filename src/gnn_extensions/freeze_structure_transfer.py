"""Root-only protocol compiler for the explicit, completed seven-arm matrix.

Execution writes the final selection receipt, never predictions. It is not
called automatically by training, tests, feature extraction or other scripts.
Root must first decide that development work is complete. All seven arms and
six contrasts are fixed here; no score-based arm or seed filtering occurs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .frozen_confirmation import COMMON_SOURCES, digest, verify_protocol

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (7, 17, 27)


def file_receipt(path):
    path = Path(path)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path))


def load_selected(path, expected_variants, seed, sources):
    artifact = json.loads(path.read_text())
    if not artifact.get("complete") or artifact.get("external_confirmation_evaluated"):
        raise ValueError("Only complete development-only artifacts may be frozen")
    fixed = dict(epochs=24, dim=64, lr=.001, weight_decay=.001, batch_size=8, eval_every=2)
    if any(artifact["config"].get(key) != value for key, value in fixed.items()):
        raise ValueError("All final arms require identical fixed24-epoch training settings")
    if artifact["config"].get("variants") != list(expected_variants) or artifact["config"].get("seeds") != [seed]:
        raise ValueError("Frozen shard config differs from its explicit grid")
    receipt_paths = dict(dataset_cache_sha256="data/processed/asep_surface.pt",
                         split_sha256="results/asep_inner_antigen_split.json",
                         external_split_sha256="results/sabdab_temporal_split.json")
    external_key = "external_development_cache_sha256" if "master_protocol_sha256" in artifact else "external_cache_sha256"
    receipt_paths[external_key] = "data/processed/sabdab_temporal_surface.pt"
    for key, local in receipt_paths.items():
        if artifact.get(key) != digest(ROOT/local):
            raise ValueError("Selected development artifact uses different data or split")
    if artifact["split"] != json.loads((ROOT/receipt_paths["split_sha256"]).read_text())["split"]:
        raise ValueError("Selected inner-training/validation membership changed")
    if "master_protocol_sha256" in artifact:
        master_path = (ROOT/artifact["config"]["master"]).resolve()
        if digest(master_path) != artifact["master_protocol_sha256"]:
            raise ValueError("PST prospective master receipt changed")
        master = json.loads(master_path.read_text())
        if (master["runtime"] != dict(torch_threads=1, interop_threads=1, deterministic_algorithms=True, device="cpu")
                or master["hashes"] != artifact["hashes"] or master["external_confirmation_evaluated"]):
            raise ValueError("PST frozen master runtime/sources differ")
        manifest_path = ROOT/master["features_directory"]/"manifest.json"
        if digest(manifest_path) != artifact["feature_manifest_sha256"]:
            raise ValueError("PST frozen representation manifest changed")
        sources[master_path.relative_to(ROOT).as_posix()] = digest(master_path)
        sources[manifest_path.relative_to(ROOT).as_posix()] = digest(manifest_path)
    else:
        if artifact.get("threads") != 1 or artifact["feature_cache_sha256"] != digest(ROOT/artifact["config"]["features"]):
            raise ValueError("MPNN runtime or frozen representation cache changed")
    observed = {(row["variant"], row["seed"]) for row in artifact["runs"]}
    if len(observed) != len(artifact["runs"]) or observed != {(variant, seed) for variant in expected_variants}:
        raise ValueError("Missing/duplicate final variant-by-seed cells")
    for source, sha in artifact["hashes"].items():
        normalized = (ROOT/source).resolve().relative_to(ROOT).as_posix()
        if digest(ROOT/normalized) != sha or normalized in sources and sources[normalized] != sha:
            raise ValueError("Training sources changed or differ between selected families")
        sources[normalized] = sha
    for row in artifact["runs"]:
        history = row["history"]
        if [item["epoch"] for item in history] != [1]+list(range(2,25,2)):
            raise ValueError("Selected history must cover the entire fixed24-epoch schedule")
        maximum = max(item["val_ap"] for item in history)
        first_best = next(item["epoch"] for item in history if item["val_ap"] == maximum)
        if row["best_epoch"] != first_best or abs(row["val"]["ap"]-maximum) > 1e-10:
            raise ValueError("Checkpoint was not selected by the declared inner-validation rule")
        checkpoint = (ROOT/row["checkpoint"]).resolve()
        if digest(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint bytes changed")
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace a root freeze")
    sources = {source: digest(ROOT/source) for source in COMMON_SOURCES}
    sources[Path(__file__).resolve().relative_to(ROOT).as_posix()] = digest(__file__)
    variants, runs, artifacts = [], [], []
    for family, names, pattern in (("mpnn", ("baseline", "capacity", "random", "pretrained"), "mpnn_surface_long_{seed}.json"),
                                    ("pst", ("none", "empty", "graph"), "pst_surface_24_v2_{seed}.json")):
        for name in names:
            adapter = []
            if family == "mpnn" and name in ("random", "pretrained"):
                adapter = [dict(cache="mpnn", source_key=name, target_key=f"mpnn_{name}", width=129)]
            if family == "pst":
                adapter = [dict(cache="pst", source_key=name, target_key="x_g", width=480)]
            variants.append(dict(name=f"{family}_{name}", family="mpnn" if family == "mpnn" else "surface",
                                 model_variant=name if family == "mpnn" else "baseline",
                                 model_kwargs=dict(dim=64, **({"initial_gate": .1} if family == "mpnn" else {})), adapters=adapter))
        for seed in SEEDS:
            path = ROOT/"results"/pattern.format(seed=seed)
            artifact = load_selected(path, names, seed, sources)
            artifacts.append(file_receipt(path))
            for row in artifact["runs"]:
                runs.append(dict(variant=f"{family}_{row['variant']}", seed=seed,
                                 checkpoint=file_receipt((ROOT/row["checkpoint"]).resolve()),
                                 threshold=row["threshold"], params=row["params"],
                                 selected_inner_epoch=row["best_epoch"], selected_inner_ap=row["val"]["ap"]))
    data = file_receipt(ROOT/"data/processed/sabdab_temporal_surface.pt")
    split = file_receipt(ROOT/"results/sabdab_temporal_split.json")
    frozen_split = json.loads((ROOT/split["path"]).read_text())
    feature_caches = {}
    for name, path in (("mpnn", "data/processed/mpnn_confirmation_aligned_v2.pt"),
                       ("pst", "data/processed/pst_confirmation_aligned.pt")):
        feature_caches[name] = dict(**file_receipt(ROOT/path), container="features", ids="test",
            alignment_path=["provenance", "alignment"], provenance_requirements=[
                dict(path=["provenance", "external_cache_sha256"], equals=data["sha256"]),
                dict(path=["provenance", "external_split_sha256"], equals=split["sha256"])])
    contrasts = [dict(name=f"{candidate}_minus_{reference}", candidate=candidate, reference=reference)
                 for candidate, reference in (("mpnn_pretrained", "mpnn_baseline"), ("mpnn_pretrained", "mpnn_capacity"),
                    ("mpnn_pretrained", "mpnn_random"), ("pst_graph", "mpnn_baseline"),
                    ("pst_graph", "pst_none"), ("pst_graph", "pst_empty"))]
    protocol = dict(schema_version=1, created_by="root", frozen=True,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(), seeds=list(SEEDS),
        confirmation_ids=frozen_split["split"]["test"], expected_confirmation_complexes=102,
        expected_confirmation_groups=69, data_cache=data, split=split,
        upstream_encoder=file_receipt(ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"),
        sources=sources, feature_caches=feature_caches, variants=variants, runs=runs, contrasts=contrasts,
        selection_artifacts=artifacts,
        selection="Explicit complete24-epoch arms, three seeds, maximum INNER253 AP and fixed validationF1 thresholds; no confirmation-based choices",
        analysis=dict(metric="ap", bootstrap_draws=5000, bootstrap_seed=1904, alpha=.05, practical_delta=.02),
        output=dict(attempt="results/structure_transfer_confirmation_attempt.json",
                    predictions="results/structure_transfer_confirmation_predictions.json",
                    summary="results/structure_transfer_confirmation_summary.json"),
        limitations=["Portable approximate-surface component pipeline, not full SurfBind reproduction",
                     "Prior development exploration is adaptive; fresh confirmation is reserved for this fixed matrix",
                     "Exact antigen identity grouping does not remove homologs or foundation-pretraining proteins"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(protocol, stream, indent=2, allow_nan=False)
    sha = digest(args.output)
    verify_protocol(args.output.resolve(), sha)
    print("Root protocol frozen and file hashes verified; no task predictions:", sha, flush=True)


if __name__ == "__main__":
    main()
