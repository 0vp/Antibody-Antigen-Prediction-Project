"""Score completed native-CA checkpoints on external DEVELOPMENT only.

There is no confirmation split option. All source hashes, training cache and
checkpoint parameter counts are verified; checkpoint digests are recorded and
checked again after loading. Existing AsEP-selected thresholds remain fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .asep_experiment import evaluate
from .external_development import development_samples, digest
from .native_ca import NativeCAPairModel, native_ca_features

ROOT = Path(__file__).resolve().parents[2]


def check_artifact(artifact):
    config = artifact["config"]
    expected = {(variant, seed) for variant in config["variants"] for seed in config["seeds"]}
    observed = [(run["variant"], run["seed"]) for run in artifact["runs"]]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("Complete unique native-modality grid required before external development")
    if any("test" in run or "external_confirmation" in run for run in artifact["runs"]):
        raise ValueError("Training artifact must not contain test predictions")
    if any(digest(ROOT/path) != sha for path, sha in artifact["hashes"].items()):
        raise ValueError("Source changed since native model training")
    if artifact["dataset_cache_sha256"] != digest(ROOT/"data/processed/asep_surface.pt"):
        raise ValueError("Training cache changed since native model training")


def contrasts(runs, groups):
    scores = {}
    for run in runs:
        for row in run["development"]["per_complex"]:
            if row["ap"] is not None:
                scores.setdefault(run["variant"], {}).setdefault(row["id"], []).append(row["ap"])
    pairs = (("native_graph", "plm_graph"), ("hybrid_graph", "plm_graph"),
             ("native_graph", "native_control"))
    result = {}
    for variant, baseline in pairs:
        if variant not in scores or baseline not in scores:
            continue
        grouped = {}
        for identifier in sorted(scores[variant].keys() & scores[baseline].keys()):
            delta = float(np.mean(scores[variant][identifier])-np.mean(scores[baseline][identifier]))
            grouped.setdefault(groups[identifier], []).append(delta)
        totals = np.array([sum(values) for values in grouped.values()])
        counts = np.array([len(values) for values in grouped.values()])
        draws = np.random.default_rng(1904).integers(len(totals), size=(5000, len(totals)))
        distribution = totals[draws].sum(1)/counts[draws].sum(1)
        result[variant+"_minus_"+baseline] = dict(delta=float(totals.sum()/counts.sum()),
            ci95=np.quantile(distribution, [.025, .975]).tolist(), exact_antigen_clusters=len(totals),
            interpretation="Exploratory external development; not untouched confirmation")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT/"results/native_ca_grouped_validation_7.json")
    parser.add_argument("--cache", type=Path, default=ROOT/"data/processed/sabdab_temporal_surface.pt")
    parser.add_argument("--split", type=Path, default=ROOT/"results/sabdab_temporal_split.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/native_external_development.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace earlier external development results")
    torch.set_num_threads(2)
    artifact = json.loads(args.runs.read_text())
    check_artifact(artifact)
    split = json.loads(args.split.read_text())
    bundle = torch.load(args.cache, map_location="cpu", weights_only=False)
    samples = development_samples(bundle, split)
    del bundle
    for sample in samples:
        for partner in ("b", "g"):
            sample[f"native_ca_{partner}"] = native_ca_features(sample, partner)
    result = dict(protocol="Native-CA checkpoint external DEVELOPMENT only; selection evidence, not confirmation",
                  inference_ids=[sample["id"] for sample in samples], development_complexes=len(samples),
                  development_complexes_without_positive_labels=sum(not bool(sample["labels"]["y_g"].sum()) for sample in samples),
                  external_confirmation_evaluated=False, complete=False,
                  training_artifact_sha256=digest(args.runs), external_cache_sha256=digest(args.cache),
                  external_split_sha256=digest(args.split), script_sha256=digest(__file__),
                  shared_development_selector_sha256=digest(Path(__file__).with_name("external_development.py")),
                  threshold_policy="AsEP inner-validation threshold unchanged; no external development threshold fitting", runs=[])
    config = artifact["config"]
    for run in artifact["runs"]:
        checkpoint = ROOT/run["checkpoint"]
        checkpoint_hash = digest(checkpoint)
        model = NativeCAPairModel(run["variant"], config["dim"], config["layers"])
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if digest(checkpoint) != checkpoint_hash:
            raise ValueError("Checkpoint changed during loading")
        if sum(parameter.numel() for parameter in model.parameters()) != run["params"]:
            raise ValueError("Checkpoint parameter count differs from training artifact")
        metrics = evaluate(model, samples, run["threshold"])
        result["runs"].append(dict(variant=run["variant"], seed=run["seed"], params=run["params"],
                                   checkpoint_sha256=checkpoint_hash, best_epoch=run["best_epoch"],
                                   threshold=run["threshold"], as_ep_validation=run["val"], development=metrics))
        result["paired_development_ap"] = contrasts(result["runs"], split["all_id_to_group"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        print(run["variant"], run["seed"], "external dev AP", round(metrics["ap"], 4), flush=True)
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
