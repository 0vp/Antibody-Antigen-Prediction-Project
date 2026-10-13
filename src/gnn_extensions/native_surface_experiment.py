"""Predeclared, single-thread train/validation native-surface component pilot.

Common author patch attention, PLM fine path, coarse/fine BCE, initialization,
optimizer and minibatch ordering are shared. Optional external DEVELOPMENT
evaluation uses only frozen development IDs after inner-validation selection.
There is no official/external confirmation evaluation or external training.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .asep_experiment import evaluate, inputs, threshold_from_rows
from .external_development import development_samples
from .inner_split import digest, load_group_split
from .models import load_upstream_encoder
from .native_ca import native_ca_features
from .native_surface import CAPACITY_PROJECTION_SEED, NativeSurfaceModel, VARIANTS
from .surface_objectives import surface_loss


ROOT = Path(__file__).resolve().parents[2]


def train(variant, seed, sets, encoder, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    reference = NativeSurfaceModel(encoder, "native_hybrid", args.dim, args.initial_gate)
    torch.manual_seed(seed)
    model = NativeSurfaceModel(encoder, variant, args.dim, args.initial_gate)
    state = model.state_dict()
    for key, value in reference.state_dict().items():
        if key in state and state[key].shape == value.shape:
            state[key] = value
    model.load_state_dict(state)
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
    refiner = model.native_refiner if model.native_refiner is not None else model.refiner
    gate = None if refiner is None else float(refiner.residue_gate.detach().tanh())
    return model, dict(variant=variant, seed=seed, best_epoch=best_epoch, threshold=threshold,
                       params=sum(parameter.numel() for parameter in model.parameters()),
                       learned_residue_gate=gate, history=history, val=val,
                       seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--initial-gate", type=float, default=.1)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--external-development", action="store_true")
    parser.add_argument("--protocol", type=Path, default=ROOT/"results/native_surface_7_protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/native_surface_grouped_7.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/native_surface_grouped_7")
    args = parser.parse_args()
    if args.output.exists() or args.protocol.exists():
        raise FileExistsError("Refusing to replace an existing result or predeclared pilot protocol")
    if min(args.epochs, args.batch_size, args.eval_every) < 1:
        raise ValueError("Positive training lengths required")
    if len(set(args.variants)) != len(args.variants) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate pilot variants/seeds are forbidden")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cache = ROOT/"data/processed/asep_surface.pt"
    cache_hash = digest(cache)
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(args.split, bundle)
    if json.loads(args.split.read_text())["provenance"]["cache_sha256"] != cache_hash:
        raise ValueError("Inner split came from a different surface cache")
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    del bundle, byid
    external = None
    external_cache = ROOT/"data/processed/sabdab_temporal_surface.pt"
    external_split = ROOT/"results/sabdab_temporal_split.json"
    if args.external_development:
        external = development_samples(torch.load(external_cache, weights_only=False, map_location="cpu"),
                                       json.loads(external_split.read_text()))
    prepared = time.perf_counter()
    for samples in list(sets.values())+([] if external is None else [external]):
        for sample in samples:
            sample["native_ca_g"] = native_ca_features(sample, "g")
    feature_seconds = time.perf_counter()-prepared
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    sources = [Path(__file__), upstream]
    sources.extend(ROOT/"src/gnn_extensions"/name for name in (
        "native_surface.py", "native_ca.py", "geometry_surface.py", "asep_surface_models.py", "asep_surface_batch.py",
        "asep_batch.py", "residue_fusion.py", "models.py", "asep_experiment.py", "inner_split.py",
        "surface_objectives.py", "ranking.py", "external_development.py"))
    protocol = dict(protocol="Predeclared exploratory native-surface feature grid; validation/development only",
                    config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                    torch_threads=1, torch_interop_threads=1, deterministic_algorithms=True,
                    split=split, split_sha256=digest(args.split), dataset_cache_sha256=cache_hash,
                    expected_grid=[dict(variant=variant, seed=seed) for seed in args.seeds for variant in args.variants],
                    native45="AA20 +25 own-partner CA/graph/density/sampled-surface descriptors, label-free; no full backbone or cross-partner geometry",
                    capacity_control=dict(input="Existing antigen480D PLM times fixed480x45 reduced-QR basis; no native geometry added",
                                          seed=CAPACITY_PROJECTION_SEED, basis="45 orthogonal unit-norm columns, sampled without consuming global model RNG",
                                          matching="native_capacity/native_geometry/native_hybrid identical active learned modules and trainable counts; baseline/common geometry_control reference counts differ and are reported"),
                    shared_initialization="Shared compatible state copied from native_hybrid reference seeded independently for every arm; common surface/PLM/head states identical",
                    objective="Equal-complex dense node BCE plus soft coarse patch BCE; unchanged across arms",
                    checkpoint_selection="Maximum inner-validation macroAP at epochs1/every2/final; F1 threshold uses that validation checkpoint only",
                    external_confirmation_evaluated=False,
                    external_development_cache_sha256=None if external is None else digest(external_cache),
                    external_split_sha256=None if external is None else digest(external_split),
                    external_development_ids=[] if external is None else [sample["id"] for sample in external],
                    hashes={path.relative_to(ROOT).as_posix(): digest(path) for path in sources})
    args.protocol.parent.mkdir(parents=True, exist_ok=True)
    args.protocol.write_text(json.dumps(protocol, indent=2, allow_nan=False), encoding="utf8")
    result = dict(protocol="Exploratory native surface feature pilot; not SurfBind/EpiFormer reproduction or independent confirmation",
                  config=protocol["config"], split=split, split_sha256=protocol["split_sha256"],
                  dataset_cache_sha256=cache_hash, hashes=protocol["hashes"],
                  frozen_pilot_protocol_sha256=digest(args.protocol), feature_preparation_seconds=feature_seconds,
                  external_confirmation_evaluated=False,
                  external_development_cache_sha256=protocol["external_development_cache_sha256"],
                  external_split_sha256=protocol["external_split_sha256"],
                  external_development_ids=protocol["external_development_ids"], complete=False, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print("Frozen pilot protocol", digest(args.protocol), "threads1", "grid", len(protocol["expected_grid"]), flush=True)
    for seed in args.seeds:
        for variant in args.variants:
            model, run = train(variant, seed, sets, encoder, args)
            checkpoint = args.checkpoint_dir/f"{variant}-{seed}.pt"
            if checkpoint.exists():
                raise FileExistsError("Refusing to replace a pilot checkpoint")
            torch.save(model.state_dict(), checkpoint)
            run["checkpoint"] = str(checkpoint)
            if external is not None:
                run["development"] = evaluate(model, external, run["threshold"])
            result["runs"].append(run)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
            print("completed", variant, seed, "val AP", round(run["val"]["ap"], 4), "external dev AP",
                  None if external is None else round(run["development"]["ap"], 4), flush=True)
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
