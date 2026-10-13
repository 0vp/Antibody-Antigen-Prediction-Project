"""Surface geometry GNN with training-only auxiliary native CA-bin targets.

No official or external confirmation evaluation is implemented. Optional
external DEVELOPMENT metrics use only the previously frozen development IDs.
All arms instantiate the same auxiliary head; w=0 intentionally omits its loss.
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
from .distance_aux import balanced_distance_loss
from .external_development import development_samples
from .inner_split import digest, load_group_split
from .models import load_upstream_encoder
from .surface_distance_aux import SurfaceDistanceModel
from .surface_objectives import surface_loss


ROOT = Path(__file__).resolve().parents[2]


def train(variant, weight, seed, sets, targets, encoder, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    reference = SurfaceDistanceModel(encoder, "geometry_graph", args.dim)
    torch.manual_seed(seed)
    model = SurfaceDistanceModel(encoder, variant, args.dim)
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
            terms = []
            for sample, output in zip(batch, outputs):
                loss = surface_loss(output, sample["labels"])
                if weight:
                    loss = loss+weight*balanced_distance_loss(output["distance"], targets[sample["id"]])
                terms.append(loss)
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
            print(variant, "aux", weight, seed, epoch, "loss", round(np.mean(losses), 4), "val AP", round(val["ap"], 4), flush=True)
            if val["ap"] > best_ap:
                best, best_ap, best_epoch = copy.deepcopy(model.state_dict()), val["ap"], epoch
    model.load_state_dict(best)
    val = evaluate(model, sets["val"])
    threshold = threshold_from_rows(val["per_complex"])
    val = evaluate(model, sets["val"], threshold, details=False)
    return model, dict(variant=variant, auxiliary_weight=weight, seed=seed, best_epoch=best_epoch,
                       threshold=threshold, params=sum(parameter.numel() for parameter in model.parameters()),
                       history=history, val=val, seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=("geometry_graph", "geometry_control"), default=["geometry_graph"])
    parser.add_argument("--weights", nargs="+", type=float, default=[0., .2])
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--targets", type=Path, default=ROOT/"data/processed/asep_inner_ca_distance_targets.pt")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--external-development", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT/"results/surface_distance_validation.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/surface_distance_validation")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace prior distance-pilot results")
    if min(args.epochs, args.batch_size, args.eval_every) < 1 or any(not np.isfinite(w) or w < 0 for w in args.weights):
        raise ValueError("Invalid training length or auxiliary weight")
    torch.set_num_threads(2)
    cache = ROOT/"data/processed/asep_surface.pt"
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(args.split, bundle)
    target_bundle = torch.load(args.targets, weights_only=False, map_location="cpu")
    targets = target_bundle["targets"]
    if set(targets) != set(split["train"]):
        raise ValueError("Auxiliary labels must contain exactly inner TRAIN IDs; no validation/test")
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    for sample in sets["train"]:
        if targets[sample["id"]].shape != (len(sample["x_b"]), len(sample["x_g"])):
            raise ValueError("Auxiliary distance target does not match graph node order")
    del bundle, byid, target_bundle
    external = None
    external_cache, external_split = ROOT/"data/processed/sabdab_temporal_surface.pt", ROOT/"results/sabdab_temporal_split.json"
    if args.external_development:
        external = development_samples(torch.load(external_cache, weights_only=False), json.loads(external_split.read_text()))
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    sources = [Path(__file__), upstream]
    sources.extend(ROOT/"src/gnn_extensions"/name for name in (
        "surface_distance_aux.py", "geometry_surface.py", "asep_surface_models.py", "asep_surface_batch.py",
        "asep_batch.py", "models.py", "asep_experiment.py", "inner_split.py", "surface_objectives.py",
        "ranking.py", "distance_aux.py", "external_development.py", "native_ca.py", "residue_fusion.py"))
    result = dict(protocol="Exploratory surface geometry GNN and train-only auxiliary CA distance supervision",
                  config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  split=split, split_sha256=digest(args.split), dataset_cache_sha256=digest(cache),
                  auxiliary_targets_sha256=digest(args.targets),
                  external_confirmation_evaluated=False,
                  external_development_cache_sha256=None if external is None else digest(external_cache),
                  external_split_sha256=None if external is None else digest(external_split),
                  hashes={path.relative_to(ROOT).as_posix(): digest(path) for path in sources}, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for variant in args.variants:
            for weight in args.weights:
                model, run = train(variant, weight, seed, sets, targets, encoder, args)
                checkpoint = args.checkpoint_dir/f"{variant}-aux{weight}-{seed}.pt"
                torch.save(model.state_dict(), checkpoint)
                run["checkpoint"] = str(checkpoint)
                if external is not None:
                    run["development"] = evaluate(model, external, run["threshold"])
                result["runs"].append(run)
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
                print("completed", variant, weight, seed, "val AP", round(run["val"]["ap"], 4),
                      "external dev AP", None if external is None else round(run["development"]["ap"], 4), flush=True)


if __name__ == "__main__":
    main()
