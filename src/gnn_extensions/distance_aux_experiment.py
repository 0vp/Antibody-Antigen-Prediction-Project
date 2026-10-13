"""TRAIN-only CA-distance objective ablation; no test evaluation entry point.

Both weights instantiate identical models and start with exactly identical
parameters, batches and optimizer settings. The existing node BCE+ranking loss
is shared. Only a training-label distance-bin CE term differs.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .asep_experiment import evaluate, inputs, threshold_from_rows
from .distance_aux import NativeCADistanceModel, balanced_distance_loss
from .inner_split import digest, load_group_split
from .native_ca import native_ca_features
from .native_ca_experiment import initialized_model
from .ranking import smooth_ap_loss

ROOT = Path(__file__).resolve().parents[2]


def validate_targets(targets, sets):
    train_ids = {sample["id"] for sample in sets["train"]}
    if set(targets) != train_ids:
        raise ValueError("Auxiliary targets must contain exactly TRAIN IDs and exclude every validation/test ID")
    for sample in sets["train"]:
        target = targets[sample["id"]]
        if target.dtype != torch.uint8 or target.shape != (len(sample["x_b"]), len(sample["x_g"])):
            raise ValueError("Auxiliary target ordering or shape differs from native nodes")
        if target.min() < 0 or target.max() > 4:
            raise ValueError("Auxiliary class IDs must lie in [0,4]")


def model_factory(seed, args):
    torch.manual_seed(seed)
    model = NativeCADistanceModel(args.variant, args.dim, args.layers)
    base = initialized_model(args.variant, seed, args.dim, args.layers)
    model.load_state_dict(base.state_dict(), strict=False)
    return model


def train(weight, seed, sets, targets, args):
    random.seed(seed)
    np.random.seed(seed)
    model = model_factory(seed, args)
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
        losses, distances = [], []
        for batch in batches:
            optimizer.zero_grad()
            outputs = model.forward_batch([inputs(sample) for sample in batch])
            terms = []
            for output, sample in zip(outputs, batch):
                logits, target = output["node"], sample["labels"]["y_g"]
                term = F.binary_cross_entropy_with_logits(logits, target)
                term = term+args.ranking_weight*smooth_ap_loss(logits, target, args.temperature)
                if weight:
                    auxiliary = balanced_distance_loss(output["distance"], targets[sample["id"]])
                    term = term+weight*auxiliary
                    distances.append(float(auxiliary.detach()))
                terms.append(term)
            loss = torch.stack(terms).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite distance auxiliary training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.extend(float(term.detach()) for term in terms)
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            val = evaluate(model, sets["val"], details=False)
            history.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_ap=val["ap"],
                                training_distance_ce=None if not distances else float(np.mean(distances))))
            print(args.variant, "distance", weight, seed, epoch, "loss", round(np.mean(losses), 4),
                  "val AP", round(val["ap"], 4), flush=True)
            if val["ap"] > best_ap:
                best, best_ap, best_epoch = copy.deepcopy(model.state_dict()), val["ap"], epoch
    model.load_state_dict(best)
    val = evaluate(model, sets["val"])
    threshold = threshold_from_rows(val["per_complex"])
    val = evaluate(model, sets["val"], threshold, details=False)
    return model, dict(variant=args.variant+"_distance_"+str(weight), distance_weight=weight,
                       seed=seed, params=sum(p.numel() for p in model.parameters()),
                       best_epoch=best_epoch, threshold=threshold, val=val, history=history,
                       seconds=time.perf_counter()-started)


def comparisons(runs):
    groups = json.loads((ROOT/"results/asep_sequence_groups.json").read_text())["groups"]
    rows = {}
    for run in runs:
        for row in run["val"]["per_complex"]:
            rows.setdefault(run["distance_weight"], {}).setdefault(row["id"], []).append(row["ap"])
    result = {}
    if 0. not in rows:
        return result
    for weight, scores in rows.items():
        if weight == 0.:
            continue
        grouped = {}
        for identifier in sorted(scores.keys() & rows[0.].keys()):
            grouped.setdefault(groups[identifier], []).append(float(np.mean(scores[identifier])-np.mean(rows[0.][identifier])))
        totals = np.array([sum(values) for values in grouped.values()])
        counts = np.array([len(values) for values in grouped.values()])
        indices = np.random.default_rng(1904).integers(len(totals), size=(5000, len(totals)))
        distribution = totals[indices].sum(1)/counts[indices].sum(1)
        result[str(weight)+"_minus_0"] = dict(delta=float(totals.sum()/counts.sum()),
            ci95=np.quantile(distribution, [.025, .975]).tolist(), exact_antigen_clusters=len(totals),
            interpretation="Exploratory inner validation with checkpoint selection on the same validation; no confirmation claim")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("plm_graph", "native_graph", "hybrid_graph"), required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=[0., .2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--targets", type=Path, default=ROOT/"data/processed/asep_inner_ca_distance_targets.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--ranking-weight", type=float, default=1.)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--output", type=Path, default=ROOT/"results/distance_aux_grouped_validation_7.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/distance_aux_grouped_validation")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace existing auxiliary results")
    if len(set(args.weights)) != len(args.weights) or 0. not in args.weights:
        raise ValueError("Unique objective weights including zero control required")
    if any(not math.isfinite(weight) or weight < 0 for weight in args.weights):
        raise ValueError("Distance weights must be finite and nonnegative")
    if min(args.epochs, args.batch_size, args.eval_every, args.layers) < 1:
        raise ValueError("Positive training lengths required")
    torch.set_num_threads(2)
    cache = ROOT/"data/processed/asep_surface.pt"
    bundle = torch.load(cache, map_location="cpu", weights_only=False)
    if json.loads(args.split.read_text()).get("pool") != "train":
        raise ValueError("Distance pilot is restricted to the original TRAIN pool")
    split = load_group_split(args.split, bundle)
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    del bundle, byid
    target_payload = torch.load(args.targets, map_location="cpu", weights_only=False)
    targets = target_payload["targets"]
    validate_targets(targets, sets)
    for samples in sets.values():
        for sample in samples:
            for partner in ("b", "g"):
                sample[f"native_ca_{partner}"] = native_ca_features(sample, partner)
    source_names = ("distance_aux_experiment.py", "distance_aux.py", "native_ca.py", "native_ca_experiment.py",
                    "asep_batch.py", "residue_fusion.py", "asep_experiment.py", "inner_split.py", "ranking.py")
    result = dict(protocol="TRAIN-only native CA-distance-bin objective ablation; not full EpiFormer or SurfBind reproduction",
                  config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  counts={name: len(values) for name, values in sets.items()}, split=split,
                  distance_bin_boundaries_angstrom=[4.5, 8., 16., 32.],
                  distance_loss="Per-complex equally weighted CE means over present bins; no global or validation class weighting",
                  targets_source=target_payload.get("source"), targets_sha256=digest(args.targets),
                  split_sha256=digest(args.split), dataset_cache_sha256=digest(cache),
                  hashes={"src/gnn_extensions/"+name: digest(ROOT/"src/gnn_extensions"/name) for name in source_names},
                  limitations=["Distance bins use bound CA, unlike any-heavy-atom binary binding labels",
                               "No true crossprotein geometry or auxiliary targets at inference",
                               "Identical unused auxiliary parameters at w0 are intentional objective control",
                               "Inner development checkpoint selection; no fresh/official test evaluation"], runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for weight in args.weights:
            model, run = train(weight, seed, sets, targets, args)
            checkpoint = args.checkpoint_dir/f"{args.variant}-distance{weight}-{seed}.pt"
            if checkpoint.exists():
                raise FileExistsError("Refusing to replace auxiliary checkpoint")
            torch.save(model.state_dict(), checkpoint)
            run["checkpoint"] = str(checkpoint)
            result["runs"].append(run)
            result["paired_val_ap"] = comparisons(result["runs"])
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
            print("completed", run["variant"], seed, "best val AP", round(run["val"]["ap"], 4),
                  "seconds", round(run["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
