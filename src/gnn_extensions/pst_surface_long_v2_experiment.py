"""Prospectively fixed24-epoch PST representation grid, DEV only.

The initial12-epoch plan is superseded before any task fits/outcomes. All three
feature arms and seeds receive24 epochs and identical inner selection. Imports
the frozen original train routine without editing feature-bound sources.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .asep_experiment import evaluate
from .external_development import development_samples
from .inner_split import digest, load_group_split
from .models import load_upstream_encoder
from .pst_features import ARMS, load_arm, replace_antigen_features
from .pst_surface_experiment import SEEDS, train
from .pst_surface_runtime import install_batch_adapter

ROOT = Path(__file__).resolve().parents[2]


def write_master(path):
    if path.exists():
        raise FileExistsError("Refusing to replace a prospectively fixed master protocol")
    extraction_path = ROOT/"results/pst_inner_development_extraction_protocol.json"
    extraction = json.loads(extraction_path.read_text())
    for source, sha in extraction["hashes"].items():
        if digest(ROOT/source) != sha:
            raise ValueError("Frozen extraction source changed")
    hashes = dict(extraction["hashes"])
    hashes[Path(__file__).relative_to(ROOT).as_posix()] = digest(__file__)
    for source in ("src/gnn_extensions/pst_surface_runtime.py", "tests/test_pst_surface_runtime.py"):
        hashes[source] = digest(ROOT/source)
    split_path = ROOT/"results/asep_inner_antigen_split.json"
    split = json.loads(split_path.read_text())["split"]
    external_split = json.loads((ROOT/"results/sabdab_temporal_split.json").read_text())["split"]
    config = dict(variants=list(ARMS), seeds=list(SEEDS), epochs=24, dim=64,
                  lr=.001, weight_decay=.001, batch_size=8, eval_every=2)
    master = dict(protocol="Prospective fixed24-epoch all-arm/all-seed PST replacement pilot, no confirmation inference",
                  budget_revision="24epochs for fairness with root MPNN24 comparison, chosen before any PST task fit or DEV outcome; original12 plan prospectively superseded",
                  config=config, expected_grid=[dict(variant=arm, seed=seed) for seed in SEEDS for arm in ARMS],
                  split=split, split_sha256=digest(split_path), external_development_ids=external_split["dev"],
                  external_split_sha256=digest(ROOT/"results/sabdab_temporal_split.json"),
                  dataset_cache_sha256=digest(ROOT/"data/processed/asep_surface.pt"),
                  external_development_cache_sha256=digest(ROOT/"data/processed/sabdab_temporal_surface.pt"),
                  feature_extraction_protocol_path=extraction_path.relative_to(ROOT).as_posix(),
                  feature_extraction_protocol_sha256=digest(extraction_path),
                  features_directory="data/processed/pst_inner_development",
                  final_feature_manifest="Bind final SHA before each shard fit; it must match the frozen extraction protocol and exact1192 input cohort",
                  model="Unchanged SurfSurfaceModel baseline,199723trainableparameters, x_g480 replacement in both point-owner and dense-residue paths",
                  initialization="All three feature arms have identical trainable initial state per seed; no arm-specific trainable module",
                  objective="Equal-complex fine node BCE+soft coarse patch BCE; AdamW and bucketed batch8 ordering unchanged",
                  selection="Maximum inner-validation macroAP among epochs1/2/4/.../24; fixed validation F1 threshold; one DEV41 evaluation per selected checkpoint",
                  diagnostic12="Inner-validation history through12 only; no separate12-epoch DEV selection or budget choice",
                  runtime=dict(torch_threads=1, interop_threads=1, deterministic_algorithms=True, device="cpu"),
                  hashes=hashes, external_confirmation_evaluated=False, pst_task_fits_started=False)
    original = ROOT/"results/pst_surface_24_master_protocol.json"
    master["implementation_revision"] = dict(
        supersedes_master_sha256=digest(original),
        reason="Original direct model lacked forward_batch; all3 attempts failed before first forward/optimizer step or task evaluation. Add existing forward_surface_batch as process-local method only; frozen original train loop, single forward, state keys, grid and all sources remain unchanged.",
        failed_attempt_protocols={str(seed): digest(ROOT/f"results/pst_surface_24_{seed}.protocol.json") for seed in SEEDS},
        adapter_tests="Synthetic tiny complete one-step training plus batched/single output and gradient parity passed before refreezing; no real task outcomes before revision")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(master, indent=2), encoding="utf8")
    return master


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=ROOT/"results/pst_surface_24_v2_master_protocol.json")
    parser.add_argument("--prepare-master", action="store_true")
    parser.add_argument("--seed-shard", type=int, choices=SEEDS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    if args.prepare_master:
        write_master(args.master)
        print("Prospectively frozen24-epoch9-cell master", digest(args.master), flush=True)
        return
    if args.seed_shard is None or args.output is None or args.checkpoint_dir is None:
        parser.error("Execution requires seed-shard, output and checkpoint-dir")
    protocol_path = args.output.with_suffix(".protocol.json")
    if args.output.exists() or protocol_path.exists():
        raise FileExistsError("Refusing to replace a development shard")
    master_hash = digest(args.master)
    master = json.loads(args.master.read_text())
    if any(digest(ROOT/path) != sha for path, sha in master["hashes"].items()):
        raise ValueError("Master source hashes changed")
    if master["config"]["epochs"] != 24 or master["config"]["variants"] != list(ARMS) or master["config"]["seeds"] != list(SEEDS):
        raise ValueError("Frozen all-arm24-epoch grid differs")
    for key, value in master["config"].items():
        setattr(args, key, value)
    args.seeds = [args.seed_shard]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    install_batch_adapter()
    cache = ROOT/"data/processed/asep_surface.pt"
    external_cache = ROOT/"data/processed/sabdab_temporal_surface.pt"
    if digest(cache) != master["dataset_cache_sha256"] or digest(external_cache) != master["external_development_cache_sha256"]:
        raise ValueError("Frozen surface input cache changed")
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(ROOT/"results/asep_inner_antigen_split.json", bundle)
    if split != master["split"]:
        raise ValueError("Frozen inner selection split changed")
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    original_sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    del bundle, byid
    external = development_samples(torch.load(external_cache, weights_only=False, map_location="cpu"),
                    json.loads((ROOT/"results/sabdab_temporal_split.json").read_text()))
    if [sample["id"] for sample in external] != master["external_development_ids"]:
        raise ValueError("Frozen development IDs changed")
    features_dir = ROOT/master["features_directory"]
    manifest_path = features_dir/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not manifest["complete"] or manifest["external_confirmation_processed"]:
        raise ValueError("Feature extraction incomplete or wrong phase")
    if manifest["protocol_sha256"] != master["feature_extraction_protocol_sha256"]:
        raise ValueError("Feature extraction differs from the fixed master plan")
    if set(manifest["ids"]) != set(split["train"]+split["val"]+master["external_development_ids"]):
        raise ValueError("Frozen feature cohort changed")
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    protocol = dict(master_protocol_sha256=master_hash, feature_manifest_sha256=digest(manifest_path), config=config,
                    hashes=master["hashes"], external_confirmation_evaluated=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf8")
    result = dict(protocol="Prospectively fixed24-epoch PST representation grid; DEVELOPMENT only",
                  config=config, split=split, split_sha256=master["split_sha256"],
                  dataset_cache_sha256=master["dataset_cache_sha256"], hashes=master["hashes"],
                  master_protocol_sha256=master_hash, frozen_pilot_protocol_sha256=digest(protocol_path),
                  feature_manifest_sha256=protocol["feature_manifest_sha256"],
                  external_confirmation_evaluated=False,
                  external_development_cache_sha256=master["external_development_cache_sha256"],
                  external_split_sha256=master["external_split_sha256"], external_development_ids=master["external_development_ids"],
                  complete=False, runs=[])
    print("Fixed24-epoch PST seed shard", args.seed_shard, "master", master_hash, flush=True)
    for variant in ARMS:
        features, _ = load_arm(features_dir, variant)
        sets = {name: replace_antigen_features(rows, features) for name, rows in original_sets.items()}
        dev = replace_antigen_features(external, features)
        if any(digest(ROOT/path) != sha for path, sha in master["hashes"].items()):
            raise ValueError("Frozen source changed before fit")
        model, run = train(variant, args.seed_shard, sets, encoder, args)
        if run["params"] != 199723:
            raise ValueError("The common trainable architecture changed")
        checkpoint = args.checkpoint_dir/f"{variant}-{args.seed_shard}.pt"
        if checkpoint.exists():
            raise FileExistsError("Refusing to replace selected checkpoint")
        torch.save(model.state_dict(), checkpoint)
        run.update(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint))
        run["development"] = evaluate(model, dev, run["threshold"])
        result["runs"].append(run)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        print("completed24", variant, args.seed_shard, "val AP", round(run["val"]["ap"],4),
              "DEV AP", round(run["development"]["ap"],4), flush=True)
        del features, sets, dev
    if len({run["initial_state_sha256"] for run in result["runs"]}) != 1:
        raise ValueError("Feature arms failed exact trainable-initialization matching")
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
