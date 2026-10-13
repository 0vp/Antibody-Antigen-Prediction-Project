"""Predeclared five-arm signed prediction-filter pilot, TRAIN/innerVAL only."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .asep_experiment import evaluate, inputs, threshold_from_rows
from .inner_split import digest, load_group_split
from .models import load_upstream_encoder
from .signed_filters import VARIANTS, SignedSurfaceModel, degree_matched_permutation
from .surface_objectives import surface_loss

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ("signed_filter_experiment.py", "signed_filters.py", "asep_surface_models.py",
                "asep_surface_batch.py", "asep_batch.py", "residue_fusion.py", "models.py",
                "asep_experiment.py", "inner_split.py", "surface_objectives.py", "ranking.py")
UPSTREAM = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"


def batch_schedule(samples, seed, epochs, batch_size):
    rng = random.Random(seed)
    schedules = []
    for _ in range(epochs):
        order = list(samples)
        rng.shuffle(order)
        batches = []
        for index in range(0, len(order), 16*batch_size):
            pool = sorted(order[index:index+16*batch_size], key=lambda sample: len(sample["x_g"]))
            batches.extend([pool[start:start+batch_size] for start in range(0, len(pool), batch_size)])
        rng.shuffle(batches)
        schedules.append([[sample["id"] for sample in batch] for batch in batches])
    return schedules


def schedule_digest(schedule):
    return hashlib.sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest()


def add_permutations(sets):
    rows = []
    for name, samples in sets.items():
        for sample in samples:
            edges, n = sample["edge_index_g"], len(sample["x_g"])
            permutation = degree_matched_permutation(edges, n, sample["id"])
            sample["signed_filter_permutation_g"] = permutation
            if name == "train":
                relabeled = permutation[edges]
                original_set = set(zip(edges[0].tolist(), edges[1].tolist()))
                changed_set = set(zip(relabeled[0].tolist(), relabeled[1].tolist()))
                rows.append(dict(id=sample["id"], nodes=n, moved_nodes=int((permutation != torch.arange(n)).sum()),
                                 edge_columns=edges.shape[1], moved_edge_columns=int((relabeled != edges).any(0).sum()),
                                 new_edges_in_set=len(changed_set-original_set), unique_original_edges=len(original_set),
                                 graph_edge_set_identical=original_set == changed_set,
                                 every_in_out_degree_preserved=all(torch.equal(torch.bincount(edges[row], minlength=n),
                                     torch.bincount(relabeled[row], minlength=n)) for row in (0, 1))))
    return dict(protocol="Fixed label-free ID-hashed permutations within exact incoming/outgoing degree classes; FAG carries original edge lengths",
                training_complexes=len(rows),
                pooled_fraction_nodes_moved=sum(row["moved_nodes"] for row in rows)/sum(row["nodes"] for row in rows),
                pooled_fraction_edge_columns_moved=sum(row["moved_edge_columns"] for row in rows)/sum(row["edge_columns"] for row in rows),
                pooled_fraction_new_unique_edges=sum(row["new_edges_in_set"] for row in rows)/sum(row["unique_original_edges"] for row in rows),
                graphs_with_identical_edge_set=sum(row["graph_edge_set_identical"] for row in rows),
                all_degrees_preserved=all(row["every_in_out_degree_preserved"] for row in rows), per_training_complex=rows)


def paired_ap(runs, groups, metric_key="val"):
    pairs = (("gpr", "baseline"), ("gpr", "gpr_permuted"),
             ("fag", "baseline"), ("fag", "fag_permuted"))
    output = {}
    for variant, baseline in pairs:
        seeds = {run["seed"] for run in runs if run["variant"] == variant} & {run["seed"] for run in runs if run["variant"] == baseline}
        if not seeds:
            continue
        scores = {variant: {}, baseline: {}}
        for run in runs:
            if run["variant"] in scores and run["seed"] in seeds:
                for row in run[metric_key]["per_complex"]:
                    if row["ap"] is not None:
                        scores[run["variant"]].setdefault(row["id"], []).append(row["ap"])
        grouped = {}
        for identifier in sorted(scores[variant].keys() & scores[baseline].keys()):
            if len(scores[variant][identifier]) != len(seeds) or len(scores[baseline][identifier]) != len(seeds):
                raise ValueError("Paired comparison missing one seed's complex metric")
            grouped.setdefault(groups[identifier], []).append(float(np.mean(scores[variant][identifier])-np.mean(scores[baseline][identifier])))
        sums = np.array([sum(values) for values in grouped.values()])
        sizes = np.array([len(values) for values in grouped.values()])
        draws = np.random.default_rng(1904).integers(len(sums), size=(5000, len(sums)))
        bootstrap = sums[draws].sum(1)/sizes[draws].sum(1)
        output[variant+"_minus_"+baseline] = dict(delta=float(sums.sum()/sizes.sum()),
            ci95=np.quantile(bootstrap, [.025, .975]).tolist(), paired_seeds=sorted(seeds),
            exact_antigen_clusters=len(sums), interpretation="Exploratory development only; four predeclared contrasts, no confirmation claim")
    return output


def make_model(encoder, variant, seed, args):
    torch.manual_seed(seed)
    reference = SignedSurfaceModel(encoder, "baseline", args.dim, args.order)
    torch.manual_seed(seed)
    model = SignedSurfaceModel(encoder, variant, args.dim, args.order)
    model.base.load_state_dict(reference.base.state_dict())
    return model


def train(variant, seed, sets, encoder, schedules, args):
    np.random.seed(seed)
    model = make_model(encoder, variant, seed, args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    byid = {sample["id"]: sample for sample in sets["train"]}
    best, best_ap, best_epoch, history = None, -1., 0, []
    started = time.perf_counter()
    for epoch, schedule in enumerate(schedules, 1):
        model.train()
        losses = []
        for identifiers in schedule:
            batch = [byid[identifier] for identifier in identifiers]
            optimizer.zero_grad()
            outputs = model.forward_batch([inputs(sample) for sample in batch])
            terms = [surface_loss(out, sample["labels"], "bce") for out, sample in zip(outputs, batch)]
            loss = torch.stack(terms).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite signed-filter training loss")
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
    parameters = None if model.filter is None else {key: value.detach().flatten().tolist() for key, value in model.filter.named_parameters()}
    return model, dict(variant=variant, seed=seed, params=sum(parameter.numel() for parameter in model.parameters()),
                       best_epoch=best_epoch, threshold=threshold, history=history, val=val,
                       learned_filter_parameters=parameters, seconds=time.perf_counter()-started,
                       batch_schedule_sha256=schedule_digest(schedules))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--protocol", type=Path, default=ROOT/"results/signed_filter_protocol.json")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.001)
    parser.add_argument("--output", type=Path, default=ROOT/"results/signed_filter_grouped_validation_7.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT/"results/checkpoints/signed_filter_grouped_validation")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if min(args.epochs, args.batch_size, args.eval_every, args.order) < 1:
        raise ValueError("Positive training lengths required")
    cache = ROOT/"data/processed/asep_surface.pt"
    bundle = torch.load(cache, map_location="cpu", weights_only=False)
    if json.loads(args.split.read_text()).get("pool") != "train":
        raise ValueError("Signed pilot restricted to original TRAIN inner development pool")
    split = load_group_split(args.split, bundle)
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    sets = {name: [byid[identifier] for identifier in split[name]] for name in ("train", "val")}
    del bundle, byid
    schedules = {seed: batch_schedule(sets["train"], seed, args.epochs, args.batch_size) for seed in args.seeds}
    permutation_diagnostic = add_permutations(sets)
    hashes = {"src/gnn_extensions/"+name: digest(ROOT/"src/gnn_extensions"/name) for name in SOURCE_NAMES}
    hashes[UPSTREAM.relative_to(ROOT).as_posix()] = digest(UPSTREAM)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key not in ("prepare_only", "protocol")}
    config["torch_threads"] = 1
    schedule_hashes = {str(seed): schedule_digest(value) for seed, value in schedules.items()}
    if args.prepare_only:
        if args.protocol.exists():
            raise FileExistsError("Refusing to replace signed-filter protocol")
        protocol = dict(protocol="Predeclared five-arm adaptive prediction-boundary filter pilot; TRAIN/innerVAL only",
                        prepared_utc=datetime.now(timezone.utc).isoformat(), config=config,
                        counts={name: len(values) for name, values in sets.items()},
                        dataset_cache_sha256=digest(cache), split_sha256=digest(args.split), hashes=hashes,
                        schedule_sha256=schedule_hashes, selection="Best epoch by inner validation AP; inner macroF1 threshold",
                        initialization="Exact common baseline state; all signed-filter parameters start atzero, identity node predictions",
                        losses="Unchanged equal-complex fine node BCE plus coarse patch BCE",
                        controls="Within exact(in,out)degree class permutation preserves every node degree; original CA lengths carried with edges",
                        interpretation="Adaptive boundary preservation on a positively assortative graph, not global heterophily",
                        external_confirmation_evaluated=False, permutation_diagnostic=permutation_diagnostic)
        args.protocol.parent.mkdir(parents=True, exist_ok=True)
        args.protocol.write_text(json.dumps(protocol, indent=2), encoding="utf8")
        print("prepared", args.protocol, "sha256", digest(args.protocol), flush=True)
        print("permutation moved node fraction", permutation_diagnostic["pooled_fraction_nodes_moved"],
              "newedge fraction", permutation_diagnostic["pooled_fraction_new_unique_edges"], flush=True)
        return
    protocol = json.loads(args.protocol.read_text())
    if protocol["config"] != config or protocol["hashes"] != hashes or protocol["schedule_sha256"] != schedule_hashes:
        raise ValueError("Source/configuration/batch schedule differs from predeclared protocol")
    if protocol["dataset_cache_sha256"] != digest(cache) or protocol["split_sha256"] != digest(args.split):
        raise ValueError("Cache/split differs from predeclared protocol")
    if args.output.exists():
        raise FileExistsError("Refusing to replace signed-filter results")
    encoder = load_upstream_encoder(UPSTREAM)
    groups = json.loads((ROOT/"results/asep_sequence_groups.json").read_text())["groups"]
    result = dict(protocol=protocol["protocol"], config=config, hashes=hashes, protocol_sha256=digest(args.protocol),
                  split=split, split_sha256=protocol["split_sha256"], dataset_cache_sha256=protocol["dataset_cache_sha256"],
                  schedule_sha256=schedule_hashes, permutation_diagnostic=permutation_diagnostic,
                  external_confirmation_evaluated=False, complete=False, runs=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for variant in args.variants:
            model, run = train(variant, seed, sets, encoder, schedules[seed], args)
            checkpoint = args.checkpoint_dir/f"{variant}-{seed}.pt"
            if checkpoint.exists():
                raise FileExistsError("Refusing to replace signed-filter checkpoint")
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
