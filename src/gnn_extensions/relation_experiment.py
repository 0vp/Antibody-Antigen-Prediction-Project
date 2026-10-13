"""Train/validation-only sequence-relation GNN component experiments.

All eligible nodes, shared surface/PLM features, initialization, optimizer,
mini-batches and per-protein coarse/fine losses match the geometry pilot.
The fixed inner split must exclude every retired official test complex.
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
from .geometry_experiment import file_digest
from .inner_split import load_group_split
from .models import load_upstream_encoder
from .relation_surface import RelationSurfaceModel, VARIANTS
from .surface_objectives import surface_loss


ROOT = Path(__file__).resolve().parents[2]


def annotated_sets(bundle, split, annotation):
    """Attach input-only sequence metadata to train/val shallow copies."""
    retired = set(bundle["split"]["test"])
    if retired & (set(split["train"]) | set(split["val"])):
        raise ValueError("Retired official test cannot enter model selection")
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {}
    for name in ("train", "val"):
        sets[name] = []
        for identifier in split[name]:
            sample, info = byid[identifier], annotation["samples"][identifier]
            copied = dict(sample)
            for key in ("seqpos_g", "chain_g"):
                copied[key] = torch.tensor(info[key], dtype=torch.long)
                if copied[key].shape != (len(sample["x_g"]),):
                    raise ValueError(f"Sequence annotations do not align: {identifier}")
            sets[name].append(copied)
    return sets


def train(variant, seed, sets, encoder, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    factory = lambda name: RelationSurfaceModel(encoder, name, args.dim, args.rbfs, args.layers, args.initial_gate)
    reference = factory("relation_graph")
    torch.manual_seed(seed)
    model = factory(variant)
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
            terms = [surface_loss(out, sample["labels"], args.objective, args.ranking_weight, args.temperature)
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
            print(variant, args.objective, seed, epoch, "loss", round(np.mean(losses), 4), "val AP", round(val["ap"], 4), flush=True)
            if val["ap"] > best_ap:
                best, best_ap, best_epoch = copy.deepcopy(model.state_dict()), val["ap"], epoch
    model.load_state_dict(best)
    val = evaluate(model, sets["val"])
    threshold = threshold_from_rows(val["per_complex"])
    val = evaluate(model, sets["val"], threshold, details=False)
    gate = None if model.refiner is None else float(model.refiner.residue_gate.detach().tanh())
    return model, dict(variant=variant, objective=args.objective, seed=seed, best_epoch=best_epoch, threshold=threshold,
                       params=sum(parameter.numel() for parameter in model.parameters()),
                       learned_residue_gate=gate, history=history, val=val,
                       seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["relation_control", "relation_graph"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--rbfs", type=int, default=8)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--initial-gate", type=float, default=.1)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--objective", choices=("bce", "rank"), default="bce")
    parser.add_argument("--ranking-weight", type=float, default=1.)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--annotations", type=Path, default=ROOT/"results/asep_sequence_positions.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/relation_grouped_validation.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/relation_grouped_validation")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_every, args.threads) < 1:
        raise ValueError("Positive training lengths and thread count required")
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite completed or partial validation results")
    torch.set_num_threads(args.threads)
    cache = ROOT/"data/processed/asep_surface.pt"
    cache_hash = file_digest(cache)
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(args.split, bundle)
    split_metadata = json.loads(args.split.read_text(encoding="utf8"))
    annotation = json.loads(args.annotations.read_text(encoding="utf8"))
    if (split_metadata["provenance"]["cache_sha256"] != cache_hash
            or annotation["provenance"]["surface_cache_sha256"] != cache_hash):
        raise ValueError("Split or sequence annotations came from a different surface dataset")
    sets = annotated_sets(bundle, split, annotation)
    del bundle, annotation
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    sources = [Path(__file__), upstream, args.split.resolve(), args.annotations.resolve()]
    sources.extend(ROOT/"src/gnn_extensions"/name for name in (
        "relation_surface.py", "sequence_annotations.py", "geometry_surface.py", "geometry_experiment.py",
        "asep_surface_models.py", "asep_surface_batch.py", "asep_batch.py", "models.py", "asep_experiment.py",
        "inner_split.py", "ranking.py", "surface_objectives.py"))
    result = dict(protocol="Exploratory train/validation-only relation-aware geometry component pilot; not SurfBind reproduction",
                  config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  split={name: [sample["id"] for sample in values] for name, values in sets.items()},
                  dataset_cache_sha256=cache_hash,
                  hashes={str(path.relative_to(ROOT)): file_digest(path) for path in sources}, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for variant in args.variants:
            model, run = train(variant, seed, sets, encoder, args)
            checkpoint = args.checkpoint_dir/f"{variant}-{seed}.pt"
            torch.save(model.state_dict(), checkpoint)
            run["checkpoint"] = str(checkpoint)
            result["runs"].append(run)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
            print("completed", variant, seed, "best val AP", round(run["val"]["ap"], 4), "seconds", round(run["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
