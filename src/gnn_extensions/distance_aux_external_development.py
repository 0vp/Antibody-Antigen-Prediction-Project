"""External DEVELOPMENT-only evaluation of completed CA-distance ablations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .asep_experiment import evaluate
from .distance_aux import NativeCADistanceModel
from .external_development import development_samples, digest
from .native_ca import native_ca_features

ROOT = Path(__file__).resolve().parents[2]


def comparisons(runs, groups):
    rows = {}
    for run in runs:
        for row in run["development"]["per_complex"]:
            if row["ap"] is not None:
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
            interpretation="Exploratory external DEVELOPMENT only; not confirmation")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT/"results/distance_aux_grouped_validation_7.json")
    parser.add_argument("--cache", type=Path, default=ROOT/"data/processed/sabdab_temporal_surface.pt")
    parser.add_argument("--split", type=Path, default=ROOT/"results/sabdab_temporal_split.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/distance_aux_external_development.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace earlier external development results")
    torch.set_num_threads(2)
    artifact = json.loads(args.runs.read_text())
    config = artifact["config"]
    expected = {(weight, seed) for weight in config["weights"] for seed in config["seeds"]}
    observed = [(run["distance_weight"], run["seed"]) for run in artifact["runs"]]
    if len(set(observed)) != len(observed) or set(observed) != expected:
        raise ValueError("Complete unique distance-weight grid required")
    if any("test" in run or "external_confirmation" in run for run in artifact["runs"]):
        raise ValueError("Input training artifact must not contain test predictions")
    if any(digest(ROOT/path) != sha for path, sha in artifact["hashes"].items()):
        raise ValueError("Source changed since distance ablation training")
    if artifact["dataset_cache_sha256"] != digest(ROOT/"data/processed/asep_surface.pt"):
        raise ValueError("Training cache changed since distance ablation training")
    split = json.loads(args.split.read_text())
    bundle = torch.load(args.cache, map_location="cpu", weights_only=False)
    samples = development_samples(bundle, split)
    del bundle
    for sample in samples:
        for partner in ("b", "g"):
            sample[f"native_ca_{partner}"] = native_ca_features(sample, partner)
    result = dict(protocol="Native CA-distance objective checkpoints on external DEVELOPMENT only; no confirmation",
                  inference_ids=[sample["id"] for sample in samples], development_complexes=len(samples),
                  external_confirmation_evaluated=False, complete=False,
                  training_artifact_sha256=digest(args.runs), external_cache_sha256=digest(args.cache),
                  external_split_sha256=digest(args.split), script_sha256=digest(__file__),
                  shared_development_selector_sha256=digest(Path(__file__).with_name("external_development.py")),
                  threshold_policy="AsEP inner-validation threshold unchanged; no external threshold fitting", runs=[])
    for run in artifact["runs"]:
        checkpoint = ROOT/run["checkpoint"]
        checkpoint_hash = digest(checkpoint)
        model = NativeCADistanceModel(config["variant"], config["dim"], config["layers"])
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if digest(checkpoint) != checkpoint_hash:
            raise ValueError("Checkpoint changed during loading")
        if sum(parameter.numel() for parameter in model.parameters()) != run["params"]:
            raise ValueError("Checkpoint parameter count differs from training artifact")
        metrics = evaluate(model, samples, run["threshold"])
        result["runs"].append(dict(variant=run["variant"], distance_weight=run["distance_weight"],
                                   seed=run["seed"], params=run["params"], checkpoint_sha256=checkpoint_hash,
                                   best_epoch=run["best_epoch"], threshold=run["threshold"],
                                   as_ep_validation=run["val"], development=metrics))
        result["paired_development_ap"] = comparisons(result["runs"], split["all_id_to_group"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        print(run["variant"], run["seed"], "external dev AP", round(metrics["ap"], 4), flush=True)
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
