"""One-thread, matched-budget structure-transfer development experiment.

Uses exactly the previously frozen inner898/253 and externalDEV41 cohorts.
There is no confirmation evaluator. Checkpoints are selected by inner AP.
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
from .mpnn_surface import MPNNSurfaceModel, VARIANTS
from .surface_objectives import surface_loss

ROOT = Path(__file__).resolve().parents[2]


def train(variant, seed, sets, encoder, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    reference = MPNNSurfaceModel(encoder, "pretrained", args.dim)
    torch.manual_seed(seed)
    model = MPNNSurfaceModel(encoder, variant, args.dim)
    common = reference.state_dict()
    model.load_state_dict({key: common[key] for key in model.state_dict()})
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
            terms = [surface_loss(out, sample["labels"]) for sample, out in zip(batch, outputs)]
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
                       params=sum(parameter.numel() for parameter in model.parameters()), history=history,
                       val=val, seconds=time.perf_counter()-started)


def attach_features(samples, features):
    for sample in samples:
        vectors = features[sample["id"]]
        for kind in ("pretrained", "random"):
            if vectors[kind].shape != (len(sample["x_g"]), 129) or not torch.isfinite(vectors[kind]).all():
                raise ValueError("Feature node order/dimension is incompatible")
            sample[f"mpnn_{kind}"] = vectors[kind]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--features", type=Path, default=ROOT/"data/processed/mpnn_inner_development.pt")
    parser.add_argument("--output", type=Path, default=ROOT/"results/mpnn_surface_development_7.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/mpnn_surface_development_7")
    args = parser.parse_args()
    protocol_path = args.output.with_suffix(".protocol.json")
    if args.output.exists() or protocol_path.exists():
        raise FileExistsError("Refusing to overwrite an experiment")
    if min(args.epochs, args.batch_size, args.eval_every) < 1:
        raise ValueError("Positive training lengths required")
    torch.set_num_threads(1)
    cache = ROOT/"data/processed/asep_surface.pt"
    split_path = ROOT/"results/asep_inner_antigen_split.json"
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(split_path, bundle)
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    del bundle, byid
    external_cache = ROOT/"data/processed/sabdab_temporal_surface.pt"
    external_split = ROOT/"results/sabdab_temporal_split.json"
    external = development_samples(torch.load(external_cache, weights_only=False), json.loads(external_split.read_text()))
    feature_cache_hash = None
    if not set(args.variants).issubset({"baseline", "capacity"}):
        feature_bundle = torch.load(args.features, weights_only=False, map_location="cpu")
        provenance = feature_bundle["provenance"]
        for field, path in (("inner_cache_sha256", cache), ("inner_split_sha256", split_path),
                            ("external_cache_sha256", external_cache), ("external_split_sha256", external_split)):
            if provenance[field] != digest(path):
                raise ValueError("Feature provenance differs from the frozen cohorts")
        all_samples = sets["train"]+sets["val"]+external
        if set(feature_bundle["features"]) != {sample["id"] for sample in all_samples}:
            raise ValueError("Feature cache must cover exactly innerTRAIN/VAL and externalDEV")
        attach_features(all_samples, feature_bundle["features"])
        feature_cache_hash = digest(args.features)
        del feature_bundle
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    sources = [Path(__file__), upstream]
    sources.extend(ROOT/"src/gnn_extensions"/name for name in (
        "mpnn_surface.py", "mpnn_features.py", "asep_surface_models.py", "asep_surface_batch.py", "asep_batch.py",
        "models.py", "asep_experiment.py", "inner_split.py", "surface_objectives.py", "ranking.py", "external_development.py", "residue_fusion.py"))
    result = dict(protocol="Exploratory frozen ProteinMPNN structure-GNN transfer; matched coarse/fine BCE and all preprocessing; not full SurfBind",
                  config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  threads=1, split=split, dataset_cache_sha256=digest(cache), split_sha256=digest(split_path),
                  feature_cache_sha256=feature_cache_hash, external_cache_sha256=digest(external_cache),
                  external_split_sha256=digest(external_split), external_confirmation_evaluated=False,
                  hashes={path.relative_to(ROOT).as_posix(): digest(path) for path in sources}, runs=[], complete=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(result, indent=2), encoding="utf8")
    for seed in args.seeds:
        for variant in args.variants:
            model, run = train(variant, seed, sets, encoder, args)
            checkpoint = args.checkpoint_dir/f"{variant}-{seed}.pt"
            torch.save(model.state_dict(), checkpoint)
            run.update(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                       development=evaluate(model, external, run["threshold"]))
            result["runs"].append(run)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
            print("completed", variant, seed, "val", round(run["val"]["ap"], 4), "DEV", round(run["development"]["ap"], 4), flush=True)
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
