"""Exploratory train/validation-only crossed geometry and ranking experiments.

This module has no test-evaluation phase. It accepts explicit, hashed training
and validation lists and checks they exclude the retired official test. Common
model parameters, optimizer, mini-batches, and data match across objectives.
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

from .asep_experiment import evaluate, inputs, paired, threshold_from_rows
from .geometry_experiment import file_digest
from .geometry_surface import GeometrySurfaceModel, VARIANTS
from .inner_split import load_group_split
from .models import load_upstream_encoder
from .surface_objectives import surface_loss


ROOT = Path(__file__).resolve().parents[2]


def training_sets(bundle, split_path=None):
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    split = bundle["split"] if split_path is None else json.loads(Path(split_path).read_text(encoding="utf8"))["split"]
    if set(split["train"]) & set(split["val"]):
        raise ValueError("Training and validation IDs overlap")
    retired = set(bundle["split"]["test"])
    if retired & (set(split["train"]) | set(split["val"])):
        raise ValueError("Retired official test IDs may not enter model selection")
    if split_path is not None:
        split = load_group_split(split_path, bundle)
    return {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}


def train(base_variant, objective, seed, sets, encoder, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    factory = lambda name: GeometrySurfaceModel(encoder, name, args.dim, args.rbfs, args.layers, args.initial_gate)
    reference = factory("geometry_graph")
    torch.manual_seed(seed)
    model = factory(base_variant)
    state = model.state_dict()
    for key, value in reference.state_dict().items():
        if key in state and state[key].shape == value.shape:
            state[key] = value
    model.load_state_dict(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_ap, best_epoch, history = None, -1., 0, []
    variant = base_variant+"_"+objective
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
            terms = [surface_loss(out, sample["labels"], objective, args.ranking_weight, args.temperature)
                     for sample, out in zip(batch, outputs)]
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
    gate = None if model.refiner is None else float(model.refiner.residue_gate.detach().tanh())
    return model, dict(variant=variant, base_variant=base_variant, objective=objective,
                       seed=seed, best_epoch=best_epoch, threshold=threshold,
                       params=sum(parameter.numel() for parameter in model.parameters()),
                       learned_residue_gate=gate, history=history, val=val,
                       seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--objectives", nargs="+", choices=("bce", "rank"), default=["bce", "rank"])
    parser.add_argument("--split", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--rbfs", type=int, default=8)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--initial-gate", type=float, default=.1)
    parser.add_argument("--ranking-weight", type=float, default=1.)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT/"results/rank_surface_validation.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/rank_surface_validation")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_every) < 1:
        raise ValueError("Positive training lengths required")
    torch.set_num_threads(2)
    cache = ROOT/"data/processed/asep_surface.pt"
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    sets = training_sets(bundle, args.split)
    del bundle
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    sources = [Path(__file__), ROOT/"src/gnn_extensions/surface_objectives.py", upstream]
    sources.extend(ROOT/"src/gnn_extensions"/name for name in (
        "asep_surface_models.py", "asep_surface_batch.py", "asep_batch.py", "models.py",
        "asep_experiment.py", "geometry_surface.py", "geometry_experiment.py", "ranking.py", "inner_split.py"))
    result = dict(protocol="Exploratory train/validation-only crossed geometry and Smooth-AP pilot; not SurfBind reproduction",
                  config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  split={name: [sample["id"] for sample in values] for name, values in sets.items()},
                  split_sha256=None if args.split is None else file_digest(args.split),
                  dataset_cache_sha256=file_digest(cache),
                  hashes={path.relative_to(ROOT).as_posix(): file_digest(path) for path in sources}, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for variant in args.variants:
            for objective in args.objectives:
                model, run = train(variant, objective, seed, sets, encoder, args)
                checkpoint = args.checkpoint_dir/f"{variant}-{objective}-{seed}.pt"
                torch.save(model.state_dict(), checkpoint)
                run["checkpoint"] = str(checkpoint)
                result["runs"].append(run)
                # Explicit baseline aliases keep the existing paired utility's
                # reference selection transparent without relabeling saved runs.
                comparison = copy.deepcopy(result["runs"])
                for item in comparison:
                    if item["variant"] == "baseline_bce":
                        item["variant"] = "baseline"
                result["paired_val_ap"] = paired(comparison, split="val")
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
                print("completed", run["variant"], seed, "best val AP", round(run["val"]["ap"], 4),
                      "seconds", round(run["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
