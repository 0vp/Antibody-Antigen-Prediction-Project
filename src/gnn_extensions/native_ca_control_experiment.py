"""Predeclared single-thread paired modality replications and hybrid control.

This standalone residue architecture is not an end-to-end SurfBind reproduction.
Only original TRAIN898/innerVAL253 are available to this training harness.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .asep_experiment import evaluate, inputs, threshold_from_rows
from .inner_split import digest, load_group_split
from .native_ca import native_ca_features
from .native_ca_control import build_model
from .ranking import smooth_ap_loss

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CELLS = ("hybrid_control:7", "plm_graph:7", "hybrid_graph:7", "plm_graph:17",
                 "hybrid_graph:17", "plm_graph:27", "hybrid_graph:27")
SOURCE_NAMES = ("native_ca_control_experiment.py", "native_ca_control.py", "native_ca.py",
                "native_ca_experiment.py", "asep_batch.py", "residue_fusion.py",
                "asep_experiment.py", "inner_split.py", "ranking.py")


def cells(values):
    result = []
    for value in values:
        variant, seed = value.split(":")
        if variant not in ("plm_graph", "hybrid_graph", "hybrid_control"):
            raise ValueError("Only predeclared paired modality/control variants are supported")
        result.append((variant, int(seed)))
    if not result or len(set(result)) != len(result):
        raise ValueError("Unique nonempty training cells required")
    return result


def paired_ap(runs, groups):
    pairs = (("hybrid_graph", "plm_graph"), ("hybrid_graph", "hybrid_control"))
    result = {}
    for variant, baseline in pairs:
        seeds = ({run["seed"] for run in runs if run["variant"] == variant}
                 & {run["seed"] for run in runs if run["variant"] == baseline})
        if not seeds:
            continue
        maps = {name: {} for name in (variant, baseline)}
        for run in runs:
            if run["variant"] in maps and run["seed"] in seeds:
                metrics = run.get("development", run.get("val"))
                for row in metrics["per_complex"]:
                    if row["ap"] is not None:
                        maps[run["variant"]].setdefault(row["id"], []).append(row["ap"])
        grouped = {}
        for identifier in sorted(maps[variant].keys() & maps[baseline].keys()):
            if len(maps[variant][identifier]) != len(seeds) or len(maps[baseline][identifier]) != len(seeds):
                raise ValueError("Paired contrast lacks one seed's complex metric")
            delta = float(np.mean(maps[variant][identifier])-np.mean(maps[baseline][identifier]))
            grouped.setdefault(groups[identifier], []).append(delta)
        totals = np.array([sum(values) for values in grouped.values()])
        counts = np.array([len(values) for values in grouped.values()])
        indices = np.random.default_rng(1904).integers(len(totals), size=(5000, len(totals)))
        draws = totals[indices].sum(1)/counts[indices].sum(1)
        result[variant+"_minus_"+baseline] = dict(delta=float(totals.sum()/counts.sum()),
            ci95=np.quantile(draws, [.025, .975]).tolist(), paired_seeds=sorted(seeds),
            exact_antigen_clusters=len(totals), interpretation="Exploratory development evidence; no confirmation")
    return result


def train(variant, seed, sets, args):
    random.seed(seed)
    np.random.seed(seed)
    model = build_model(variant, seed, args.dim, args.layers)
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
            terms = [F.binary_cross_entropy_with_logits(out["node"], sample["labels"]["y_g"])
                     +args.ranking_weight*smooth_ap_loss(out["node"], sample["labels"]["y_g"], args.temperature)
                     for out, sample in zip(outputs, batch)]
            loss = torch.stack(terms).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite control/replication training loss")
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
                       best_epoch=best_epoch, threshold=threshold, val=val, history=history,
                       torch_threads=args.torch_threads, seconds=time.perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", default=list(DEFAULT_CELLS))
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--protocol", type=Path, default=ROOT/"results/native_ca_control_protocol.json")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--ranking-weight", type=float, default=1.)
    parser.add_argument("--temperature", type=float, default=.2)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--output", type=Path, default=ROOT/"results/native_ca_control_replications.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/native_ca_control_replications")
    args = parser.parse_args()
    selected_cells = cells(args.cells)
    if min(args.epochs, args.batch_size, args.eval_every, args.layers, args.torch_threads) < 1:
        raise ValueError("Positive training lengths and thread count required")
    torch.set_num_threads(args.torch_threads)
    cache = ROOT/"data/processed/asep_surface.pt"
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key not in ("prepare_only", "protocol")}
    hashes = {"src/gnn_extensions/"+name: digest(ROOT/"src/gnn_extensions"/name) for name in SOURCE_NAMES}
    if args.prepare_only:
        if args.protocol.exists():
            raise FileExistsError("Refusing to replace predeclared control protocol")
        protocol = dict(protocol="Predeclared single-thread compact native/PLM paired graph diagnostic; development only",
                        prepared_utc=datetime.now(timezone.utc).isoformat(), config=config,
                        cells=[dict(variant=variant, seed=seed) for variant, seed in selected_cells],
                        split_sha256=digest(args.split), dataset_cache_sha256=digest(cache), hashes=hashes,
                        selection="Best epoch by AsEP inner validation AP; thresholds by inner validation macroF1",
                        external_confirmation_evaluated=False,
                        limitations=["Standalone paired-residue architecture; no SurfBind surface patch encoder",
                                     "Hybrid/PLM differ by6144 input projection parameters",
                                     "Hybrid nodewise control exactly matches hybrid graph parameters and crossattention",
                                     "Historical seed7 two-thread pilot is excluded from paired three-seed replication summary"])
        args.protocol.parent.mkdir(parents=True, exist_ok=True)
        args.protocol.write_text(json.dumps(protocol, indent=2), encoding="utf8")
        print("prepared", args.protocol, "sha256", digest(args.protocol), flush=True)
        return
    protocol = json.loads(args.protocol.read_text())
    if protocol["config"] != config or protocol["hashes"] != hashes:
        raise ValueError("Configuration/source differs from predeclared control protocol")
    if protocol["split_sha256"] != digest(args.split) or protocol["dataset_cache_sha256"] != digest(cache):
        raise ValueError("Split/cache differs from predeclared control protocol")
    if args.output.exists():
        raise FileExistsError("Refusing to replace control replication results")
    bundle = torch.load(cache, map_location="cpu", weights_only=False)
    if json.loads(args.split.read_text()).get("pool") != "train":
        raise ValueError("Only original TRAIN inner development pool allowed")
    split = load_group_split(args.split, bundle)
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    del bundle, byid
    for samples in sets.values():
        for sample in samples:
            for partner in ("b", "g"):
                sample[f"native_ca_{partner}"] = native_ca_features(sample, partner)
    groups = json.loads((ROOT/"results/asep_sequence_groups.json").read_text())["groups"]
    result = dict(protocol=protocol["protocol"], config=config, cells=protocol["cells"],
                  protocol_sha256=digest(args.protocol), split=split, split_sha256=protocol["split_sha256"],
                  dataset_cache_sha256=protocol["dataset_cache_sha256"], hashes=hashes,
                  counts={name: len(values) for name, values in sets.items()},
                  external_confirmation_evaluated=False, complete=False, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for variant, seed in selected_cells:
        model, run = train(variant, seed, sets, args)
        checkpoint = args.checkpoint_dir/f"{variant}-{seed}.pt"
        if checkpoint.exists():
            raise FileExistsError("Refusing to replace control replication checkpoint")
        torch.save(model.state_dict(), checkpoint)
        run.update(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint))
        result["runs"].append(run)
        result["paired_val_ap"] = paired_ap(result["runs"], groups)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        print("completed", variant, seed, "best val AP", round(run["val"]["ap"], 4),
              "seconds", round(run["seconds"], 1), flush=True)
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
