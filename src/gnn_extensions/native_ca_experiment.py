"""Bounded native-CA/PLM modality pilot on TRAIN-only grouped development data.

There is deliberately no external or official-test evaluation path. This small
paired-residue diagnostic does not contain the author surface patch encoder,
and its absolute metrics must not be described as the SurfBind baseline.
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
from torch.nn import functional as F

from .asep_experiment import evaluate, inputs, threshold_from_rows
from .inner_split import digest, load_group_split
from .native_ca import NATIVE_DIM, VARIANTS, NativeCAPairModel, native_ca_features
from .ranking import smooth_ap_loss

ROOT = Path(__file__).resolve().parents[2]


def initialized_model(variant, seed, dim, layers):
    torch.manual_seed(seed)
    reference = NativeCAPairModel("hybrid_graph", dim, layers)
    torch.manual_seed(seed)
    model = NativeCAPairModel(variant, dim, layers)
    state, common = model.state_dict(), reference.state_dict()
    for key in state:
        if key in common and state[key].shape == common[key].shape:
            state[key] = common[key]
    if variant == "native_control":
        # Match the underlying local root/neighbor maps as well as all common
        # modules; only the neighbor input is replaced by a local nonlinear view.
        for partner in ("b", "g"):
            for layer in range(layers):
                base = f"local_{partner}.{layer}."
                state[base+"linear.weight"] = torch.cat([common[base+"lin_r.weight"],
                                                         common[base+"lin_l.weight"]], 1)
                state[base+"linear.bias"] = common[base+"lin_l.bias"]
    model.load_state_dict(state)
    return model


def train(variant, seed, sets, args):
    random.seed(seed)
    np.random.seed(seed)
    model = initialized_model(variant, seed, args.dim, args.layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best, best_ap, best_epoch = [], None, -1., 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        order = list(sets["train"])
        random.shuffle(order)
        batches = []
        for index in range(0, len(order), 16*args.batch_size):
            pool = sorted(order[index:index+16*args.batch_size], key=lambda sample: len(sample["x_g"]))
            batches.extend([pool[start:start+args.batch_size] for start in range(0, len(pool), args.batch_size)])
        random.shuffle(batches)
        losses = []
        for batch in batches:
            optimizer.zero_grad()
            outputs = model.forward_batch([inputs(sample) for sample in batch])
            terms = []
            for output, sample in zip(outputs, batch):
                logits, target = output["node"], sample["labels"]["y_g"]
                term = F.binary_cross_entropy_with_logits(logits, target)
                if args.objective == "rank":
                    term = term+args.ranking_weight*smooth_ap_loss(logits, target, args.temperature)
                terms.append(term)
            loss = torch.stack(terms).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite pilot training loss")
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
    return model, dict(variant=variant, seed=seed, params=sum(p.numel() for p in model.parameters()),
                       best_epoch=best_epoch, threshold=threshold, history=history,
                       val=val, seconds=time.perf_counter()-started)


def paired_validation(runs):
    groups = json.loads((ROOT/"results/asep_sequence_groups.json").read_text())["groups"]
    values = {}
    for run in runs:
        for row in run["val"]["per_complex"]:
            values.setdefault(run["variant"], {}).setdefault(row["id"], []).append(row["ap"])
    contrasts = (("native_graph", "plm_graph"), ("hybrid_graph", "plm_graph"),
                 ("native_graph", "native_control"))
    output = {}
    for variant, baseline in contrasts:
        if variant not in values or baseline not in values:
            continue
        grouped = {}
        for identifier in sorted(values[variant].keys() & values[baseline].keys()):
            delta = float(np.mean(values[variant][identifier])-np.mean(values[baseline][identifier]))
            grouped.setdefault(groups[identifier], []).append(delta)
        cluster_values = list(grouped.values())
        totals = np.array([sum(cluster) for cluster in cluster_values])
        sizes = np.array([len(cluster) for cluster in cluster_values])
        draws = np.random.default_rng(1904).integers(len(cluster_values), size=(5000, len(cluster_values)))
        distribution = totals[draws].sum(1)/sizes[draws].sum(1)
        output[variant+"_minus_"+baseline] = dict(delta=float(totals.sum()/sizes.sum()),
            ci95=np.quantile(distribution, [.025, .975]).tolist(), exact_antigen_clusters=len(cluster_values),
            interpretation="Exploratory validation only; checkpoint selection and comparison use the same inner validation data")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--objective", choices=("bce", "rank"), default="rank")
    parser.add_argument("--ranking-weight", type=float, default=1.)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--output", type=Path, default=ROOT/"results/native_ca_grouped_validation_7.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/native_ca_grouped_validation")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace pilot results")
    if min(args.epochs, args.batch_size, args.eval_every, args.layers) < 1:
        raise ValueError("Positive training lengths required")
    torch.set_num_threads(2)
    cache = ROOT/"data/processed/asep_surface.pt"
    bundle = torch.load(cache, map_location="cpu", weights_only=False)
    artifact = json.loads(args.split.read_text())
    if artifact.get("pool") != "train":
        raise ValueError("This bounded pilot is restricted to the original TRAIN pool")
    split = load_group_split(args.split, bundle)
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    del bundle, byid
    started = time.perf_counter()
    for samples in sets.values():
        for sample in samples:
            for partner in ("b", "g"):
                sample[f"native_ca_{partner}"] = native_ca_features(sample, partner)
    sources = [Path(__file__), ROOT/"src/gnn_extensions/native_ca.py"]
    sources.extend(ROOT/"src/gnn_extensions"/name for name in (
        "asep_batch.py", "residue_fusion.py", "asep_experiment.py", "inner_split.py", "ranking.py"))
    result = dict(protocol="Exploratory native-CA feature-modality pilot; compact paired-residue model, not SurfBind/EpiFormer reproduction",
                  config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  counts={name: len(samples) for name, samples in sets.items()}, split=split,
                  native_feature_dim=NATIVE_DIM, feature_preparation_seconds=time.perf_counter()-started,
                  objective="Per-complex node BCE"+(" + Smooth-AP" if args.objective == "rank" else ""),
                  scope=["Original TRAIN-only inner validation; no official/fresh test predictions",
                         "CA and sampled surface invariants; not complete backbone angles or frames",
                         "Native graph/control have exactly matched parameters; PLM projection dimensions differ",
                         "No author surface patch encoder or coarse surface loss; absolute scores are diagnostic only"],
                  split_sha256=digest(args.split), dataset_cache_sha256=digest(cache),
                  hashes={source.relative_to(ROOT).as_posix(): digest(source) for source in sources}, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for variant in args.variants:
            model, run = train(variant, seed, sets, args)
            checkpoint = args.checkpoint_dir/f"{variant}-{seed}.pt"
            if checkpoint.exists():
                raise FileExistsError("Refusing to replace pilot checkpoint")
            torch.save(model.state_dict(), checkpoint)
            run["checkpoint"] = str(checkpoint)
            result["runs"].append(run)
            result["paired_val_ap"] = paired_validation(result["runs"])
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
            print("completed", variant, seed, "best val AP", round(run["val"]["ap"], 4),
                  "seconds", round(run["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
