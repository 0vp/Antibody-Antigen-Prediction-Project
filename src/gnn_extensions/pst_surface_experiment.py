"""Matched antigen-representation replacement, inner validation and DEV only.

All arms train the identical SurfSurfaceModel baseline with equal initialization,
budget and loss. The 480D antigen representations alone change in both point
owner and fine residue paths. There is no external confirmation evaluator.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .asep_experiment import evaluate, inputs, threshold_from_rows
from .asep_surface_models import SurfSurfaceModel
from .external_development import development_samples
from .inner_split import digest, load_group_split
from .models import load_upstream_encoder
from .pst_features import ARMS, load_arm, replace_antigen_features
from .surface_objectives import surface_loss

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (7, 17, 27)


def state_digest(model):
    value = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        value.update(key.encode())
        value.update(str(tuple(tensor.shape)).encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def train(variant, seed, sets, encoder, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = SurfSurfaceModel(encoder, "baseline", args.dim)
    initial_state_sha256 = state_digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_ap, best_epoch, history = None, -1., 0, []
    started = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        order = list(sets["train"])
        random.shuffle(order)
        batches = []
        for start in range(0, len(order), args.batch_size*16):
            pool = sorted(order[start:start+args.batch_size*16], key=lambda sample: len(sample["x_g"]))
            batches.extend([pool[index:index+args.batch_size] for index in range(0, len(pool), args.batch_size)])
        random.shuffle(batches)
        losses = []
        for batch in batches:
            optimizer.zero_grad()
            outputs = model.forward_batch([inputs(sample) for sample in batch])
            terms = [surface_loss(output, sample["labels"], "bce") for output, sample in zip(outputs, batch)]
            loss = torch.stack(terms).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.extend(float(term.detach()) for term in terms)
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            val = evaluate(model, sets["val"], details=False)
            history.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_ap=val["ap"]))
            print(variant, seed, epoch, "loss", round(np.mean(losses), 4), "val AP", round(val["ap"], 4), flush=True)
            if val["ap"] > best_ap:
                best, best_ap, best_epoch = copy.deepcopy(model.state_dict()), val["ap"], epoch
    model.load_state_dict(best)
    val = evaluate(model, sets["val"])
    threshold = threshold_from_rows(val["per_complex"])
    val = evaluate(model, sets["val"], threshold, details=False)
    return model, dict(variant=variant, seed=seed, best_epoch=best_epoch, threshold=threshold,
                       params=sum(parameter.numel() for parameter in model.parameters()),
                       initial_state_sha256=initial_state_sha256, history=history, val=val,
                       seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT/"data/processed/pst_inner_development")
    parser.add_argument("--seed-shard", type=int, choices=SEEDS,
                        help="Execute one seed from the full predeclared9-cell grid")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    # Budgets deliberately fixed by the pre-extraction declaration.
    args = parser.parse_args()
    args.epochs, args.dim, args.lr, args.weight_decay = 12, 64, .001, .001
    args.batch_size, args.eval_every = 8, 2
    args.seeds = list(SEEDS) if args.seed_shard is None else [args.seed_shard]
    args.variants = list(ARMS)
    protocol_path = args.output.with_suffix(".protocol.json")
    if args.output.exists() or protocol_path.exists():
        raise FileExistsError("Refusing to replace a development protocol/result")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cache = ROOT/"data/processed/asep_surface.pt"
    split_path = ROOT/"results/asep_inner_antigen_split.json"
    cache_hash = digest(cache)
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(split_path, bundle)
    if json.loads(split_path.read_text())["provenance"]["cache_sha256"] != cache_hash:
        raise ValueError("Inner split came from a different surface cache")
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    original_sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    del bundle, byid
    external_cache = ROOT/"data/processed/sabdab_temporal_surface.pt"
    external_split = ROOT/"results/sabdab_temporal_split.json"
    external = development_samples(torch.load(external_cache, weights_only=False, map_location="cpu"),
                                   json.loads(external_split.read_text()))
    manifest_path = args.features/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not manifest["complete"] or manifest["external_confirmation_processed"]:
        raise ValueError("PST extraction must complete without confirmation")
    extraction_path = ROOT/manifest["protocol_path"]
    if digest(extraction_path) != manifest["protocol_sha256"]:
        raise ValueError("Extraction protocol changed")
    extraction = json.loads(extraction_path.read_text())
    expected_ids = set(split["train"]+split["val"]+[s["id"] for s in external])
    if set(manifest["ids"]) != expected_ids:
        raise ValueError("Feature IDs differ from the intended selection/development cohort")
    declared = extraction["predeclared_training"]
    if declared["variants"] != list(ARMS) or declared["seeds"] != list(SEEDS) or declared["epochs"] != args.epochs:
        raise ValueError("Training configuration differs from the pre-extraction declaration")
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    sources = [Path(__file__), upstream]
    sources.extend(ROOT/"src/gnn_extensions"/name for name in (
        "pst_features.py", "asep_surface_models.py", "asep_surface_batch.py", "asep_batch.py", "residue_fusion.py",
        "models.py", "asep_experiment.py", "inner_split.py", "surface_objectives.py", "ranking.py", "external_development.py"))
    protocol = dict(protocol="Predeclared9-cell PST representation replacement; inner validation and externalDEV only",
                    config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                    torch_threads=1, torch_interop_threads=1, deterministic_algorithms=True,
                    full_expected_grid=[dict(variant=variant, seed=seed) for seed in SEEDS for variant in ARMS],
                    executed_grid=[dict(variant=variant, seed=seed) for seed in args.seeds for variant in ARMS],
                    split=split, split_sha256=digest(split_path), dataset_cache_sha256=cache_hash,
                    feature_manifest_sha256=digest(manifest_path), feature_extraction_protocol_sha256=digest(extraction_path),
                    shared_initialization="Identical SurfSurfaceModel baseline constructed from each seed; no arm-dependent trainable modules",
                    objective="Equal-complex dense node BCE+soft coarse patch BCE, same across arms",
                    checkpoint_selection="Maximum inner-val macroAP at1/every2/final; valF1 threshold at selected checkpoint",
                    external_confirmation_evaluated=False, external_development_cache_sha256=digest(external_cache),
                    external_split_sha256=digest(external_split), external_development_ids=[s["id"] for s in external],
                    hashes={path.relative_to(ROOT).as_posix(): digest(path) for path in sources})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf8")
    result = dict(protocol="Exploratory PST antigen representation replacement, not full SurfBind reproduction or confirmation",
                  config=protocol["config"], split=split, split_sha256=protocol["split_sha256"],
                  dataset_cache_sha256=cache_hash, hashes=protocol["hashes"], frozen_pilot_protocol_sha256=digest(protocol_path),
                  feature_manifest_sha256=protocol["feature_manifest_sha256"], feature_extraction_protocol_sha256=digest(extraction_path),
                  external_confirmation_evaluated=False,
                  external_development_cache_sha256=protocol["external_development_cache_sha256"],
                  external_split_sha256=protocol["external_split_sha256"], external_development_ids=protocol["external_development_ids"],
                  complete=False, runs=[])
    print("Frozen PST training protocol", digest(protocol_path), "grid", len(protocol["executed_grid"]), flush=True)
    # Load one arm at a time to limit memory. Each seed resets initialization and
    # Python minibatch RNG, so iteration order does not affect any fit.
    for variant in ARMS:
        features, checked_manifest = load_arm(args.features, variant)
        sets = {name: replace_antigen_features(values, features) for name, values in original_sets.items()}
        dev = replace_antigen_features(external, features)
        for seed in args.seeds:
            if any(digest(ROOT/path) != sha for path, sha in protocol["hashes"].items()):
                raise ValueError("Training source changed after protocol freeze")
            model, run = train(variant, seed, sets, encoder, args)
            checkpoint = args.checkpoint_dir/f"{variant}-{seed}.pt"
            if checkpoint.exists():
                raise FileExistsError("Refusing to replace a selected checkpoint")
            torch.save(model.state_dict(), checkpoint)
            run["checkpoint"] = str(checkpoint)
            run["checkpoint_sha256"] = digest(checkpoint)
            run["development"] = evaluate(model, dev, run["threshold"])
            result["runs"].append(run)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
            print("completed", variant, seed, "val AP", round(run["val"]["ap"], 4),
                  "DEV AP", round(run["development"]["ap"], 4), flush=True)
        del features, sets, dev
    for seed in args.seeds:
        if len({run["initial_state_sha256"] for run in result["runs"] if run["seed"] == seed}) != 1:
            raise ValueError("Feature arms did not share exact trainable initialization")
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
