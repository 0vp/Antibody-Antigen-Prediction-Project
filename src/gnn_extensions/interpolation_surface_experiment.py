"""Inner train/validation pilot, followed by external DEVELOPMENT only.

No confirmation selector or test evaluation exists. Shared initialization,
batch order, optimizer and fine/coarse BCE remain identical across all arms.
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
from torch.nn import functional as F

from .asep_experiment import evaluate, inputs, threshold_from_rows
from .external_development import development_samples, digest
from .inner_split import load_group_split
from .interpolation_surface import InterpolationSurfaceModel, VARIANTS
from .models import load_upstream_encoder


ROOT = Path(__file__).resolve().parents[2]


def tensor_digest(state):
    result = hashlib.sha256()
    for key, value in sorted(state.items()):
        result.update(key.encode())
        result.update(value.detach().contiguous().numpy().tobytes())
    return result.hexdigest()


def train(variant, seed, sets, encoder, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    factory = lambda name: InterpolationSurfaceModel(encoder, name, args.dim, args.rbfs, args.initial_gate)
    reference = factory("interpolation_graph")
    torch.manual_seed(seed)
    model = factory(variant)
    state = model.state_dict()
    for key, value in reference.state_dict().items():
        if key in state and state[key].shape == value.shape:
            state[key] = value
    model.load_state_dict(state)
    common_initialization = tensor_digest(model.base.state_dict())
    optional_initialization = None if model.interpolation is None else tensor_digest(model.interpolation.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_ap, best_epoch, history, batch_schedule = None, -1., 0, [], []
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
        batch_schedule.append([[sample["id"] for sample in batch] for batch in batches])
        losses = []
        for batch in batches:
            optimizer.zero_grad()
            outputs = model.forward_batch([inputs(sample) for sample in batch])
            terms = [F.binary_cross_entropy_with_logits(out["node"], sample["labels"]["y_g"])
                     + F.binary_cross_entropy_with_logits(out["coarse"], sample["labels"]["coarse_y_g"])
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
    val = evaluate(model, sets["val"], threshold)
    gate = None if model.interpolation is None else float(model.interpolation.gate.detach().tanh())
    return model, dict(variant=variant, seed=seed, best_epoch=best_epoch, threshold=threshold,
                       params=sum(parameter.numel() for parameter in model.parameters()), learned_gate=gate,
                       common_initialization_sha256=common_initialization,
                       optional_initialization_sha256=optional_initialization,
                       batch_schedule_sha256=hashlib.sha256(json.dumps(batch_schedule, separators=(",", ":")).encode()).hexdigest(),
                       history=history, val=val, seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--rbfs", type=int, default=8)
    parser.add_argument("--initial-gate", type=float, default=.1)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/interpolation_surface_grouped_7.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/interpolation_surface_grouped_7")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_every) < 1 or args.output.exists():
        raise ValueError("Positive training lengths and a new output artifact required")
    torch.set_num_threads(1)
    cache = ROOT/"data/processed/asep_surface.pt"
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(args.split, bundle)
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    del byid, bundle
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    source_names = ("interpolation_surface_experiment.py", "interpolation_surface.py", "asep_surface_models.py",
                    "asep_surface_batch.py", "asep_batch.py", "models.py", "asep_experiment.py", "inner_split.py", "external_development.py")
    sources = [ROOT/"src/gnn_extensions"/name for name in source_names] + [upstream]
    result = dict(protocol="Exploratory surface interpolation component pilot; inner selection plus external DEVELOPMENT only",
                  config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  threads=1, torch_version=torch.__version__, torch_build=torch.__config__.show(),
                  split=split, split_sha256=digest(args.split), dataset_cache_sha256=digest(cache),
                  hashes={path.relative_to(ROOT).as_posix(): digest(path) for path in sources},
                  external_confirmation_evaluated=False, complete=False, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for variant in args.variants:
            model, run = train(variant, seed, sets, encoder, args)
            checkpoint = args.checkpoint_dir/f"{variant}-{seed}.pt"
            torch.save(model.state_dict(), checkpoint)
            run.update(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint))
            result["runs"].append(run)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    for seed in args.seeds:
        runs = [run for run in result["runs"] if run["seed"] == seed]
        if len({run["common_initialization_sha256"] for run in runs}) != 1 or len({run["batch_schedule_sha256"] for run in runs}) != 1:
            raise ValueError("Common initialization or training batches differ across arms")
        matched = [run for run in runs if run["variant"] != "baseline"]
        if len({run["params"] for run in matched}) > 1 or len({run["optional_initialization_sha256"] for run in matched}) > 1:
            raise ValueError("Graph/control parameter count or initialization differs")
    external_cache = ROOT/"data/processed/sabdab_temporal_surface.pt"
    external_split = ROOT/"results/sabdab_temporal_split.json"
    development = development_samples(torch.load(external_cache, weights_only=False, map_location="cpu"),
                                      json.loads(external_split.read_text()))
    result.update(external_cache_sha256=digest(external_cache), external_split_sha256=digest(external_split),
                  development_ids=[sample["id"] for sample in development])
    for run in result["runs"]:
        model = InterpolationSurfaceModel(encoder, run["variant"], args.dim, args.rbfs, args.initial_gate)
        model.load_state_dict(torch.load(run["checkpoint"], weights_only=True, map_location="cpu"))
        run["development"] = evaluate(model, development, run["threshold"])
        print(run["variant"], run["seed"], "external DEV AP", round(run["development"]["ap"], 4), flush=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
