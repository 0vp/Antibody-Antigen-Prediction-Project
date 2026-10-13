"""Validation-only training of an APPNP-inspired surface prediction graph.

Restart .5, ten steps and unweighted native contacts were selected in a prior
40-cell validation-only postprocessing grid. This pilot is continued model
development, not an independent confirmation of that selection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .asep_experiment import evaluate, inputs, threshold_from_rows
from .inner_split import load_group_split
from .models import load_upstream_encoder
from .propagation_surface import PropagationSurfaceModel, VARIANTS
from .surface_objectives import surface_loss


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train(variant, objective, seed, sets, encoder, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = PropagationSurfaceModel(encoder, variant, args.dim, args.restart, args.steps)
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
            print(variant, objective, seed, epoch, "loss", round(np.mean(losses), 4), "val AP", round(val["ap"], 4), flush=True)
            if val["ap"] > best_ap:
                best, best_ap, best_epoch = copy.deepcopy(model.state_dict()), val["ap"], epoch
    model.load_state_dict(best)
    val = evaluate(model, sets["val"])
    threshold = threshold_from_rows(val["per_complex"])
    val = evaluate(model, sets["val"], threshold, details=False)
    return model, dict(variant=variant+"_"+objective, base_variant=variant, objective=objective,
                       seed=seed, best_epoch=best_epoch, threshold=threshold,
                       params=sum(parameter.numel() for parameter in model.parameters()),
                       history=history, val=val, seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--objectives", nargs="+", choices=("bce", "rank"), default=["bce"])
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--restart", type=float, default=.5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--ranking-weight", type=float, default=1.)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT/"results/propagation_surface_validation.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/propagation_surface_validation")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_every) < 1:
        raise ValueError("Positive training lengths required")
    torch.set_num_threads(2)
    cache = ROOT/"data/processed/asep_surface.pt"
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(args.split, bundle)
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    for samples in sets.values():
        for sample in samples:
            seed = int(hashlib.sha256(sample["id"].encode()).hexdigest()[:8], 16)
            sample["propagation_permutation"] = torch.randperm(len(sample["x_g"]), generator=torch.Generator().manual_seed(seed))
    del byid, bundle
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    sources = [Path(__file__), ROOT/"src/gnn_extensions/propagation_surface.py", upstream]
    sources.extend(ROOT/"src/gnn_extensions"/name for name in (
        "asep_surface_models.py", "asep_surface_batch.py", "asep_batch.py", "models.py", "asep_experiment.py",
        "inner_split.py", "surface_objectives.py", "ranking.py", "graph_propagation.py"))
    result = dict(protocol="Exploratory validation-only APPNP-inspired prediction propagation; not SurfBind reproduction",
                  config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  split=split, split_sha256=digest(args.split), dataset_cache_sha256=digest(cache),
                  hashes={path.relative_to(ROOT).as_posix(): digest(path) for path in sources}, runs=[])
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
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
                print("completed", run["variant"], seed, "best val AP", round(run["val"]["ap"], 4),
                      "seconds", round(run["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
