"""Evaluate completed development checkpoints on external DEVELOPMENT only.

The separate confirmation cohort is deliberately inaccessible to this CLI:
there is no split selector or confirmation option. Checkpoint selection and F1
thresholds remain those selected by the corresponding AsEP inner validation.
External development can inform later choices, so its results are exploratory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .asep_experiment import evaluate
from .models import load_upstream_encoder


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def development_samples(bundle, frozen_split):
    split = frozen_split["split"]
    if set(split) != {"dev", "test"} or set(split["dev"]) & set(split["test"]):
        raise ValueError("Malformed external development/confirmation split")
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    if len(byid) != len(bundle["samples"]):
        raise ValueError("Duplicate external sample IDs")
    if set(byid) != set(split["dev"]+split["test"]):
        raise ValueError("External cache does not match the label-blind frozen cohort")
    # Explicitly enumerate only development IDs. No confirmation predictions,
    # aggregate metrics, per-example labels, or examples leave this function.
    return [byid[identifier] for identifier in split["dev"]]


def check_complete(artifact):
    config = artifact["config"]
    objectives = config.get("objectives", [config.get("objective", "bce")])
    expected = {(variant, objective, seed) for variant in config["variants"]
                for objective in objectives for seed in config["seeds"]}
    observed = []
    for row in artifact["runs"]:
        observed.append((row.get("base_variant", row["variant"]), row.get("objective", "bce"), row["seed"]))
        if "test" in row or "external_confirmation" in row:
            raise ValueError("Input checkpoint artifact already contains test predictions")
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("Partial or duplicated development run grid")
    if any(digest(ROOT/path) != sha for path, sha in artifact["hashes"].items()):
        raise ValueError("Training source differs from the saved development artifact")


def make_model(family, artifact, run, encoder):
    config = artifact["config"]
    variant = run.get("base_variant", run["variant"])
    dim = config["dim"]
    if family in ("geometry", "rank"):
        from .geometry_surface import GeometrySurfaceModel
        return GeometrySurfaceModel(encoder, variant, dim, config["rbfs"], config["layers"], config["initial_gate"])
    if family == "link":
        from .link_surface import LinkSurfaceModel
        return LinkSurfaceModel(encoder, variant, dim, config["initial_gate"])
    if family == "relation":
        from .relation_surface import RelationSurfaceModel
        return RelationSurfaceModel(encoder, variant, dim, config["rbfs"], config["layers"], config["initial_gate"])
    if family == "propagation":
        from .propagation_surface import PropagationSurfaceModel
        return PropagationSurfaceModel(encoder, variant, dim, config["restart"], config["steps"])
    raise ValueError(f"Unknown development model family: {family}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True,
                        help="JSON list of {family, run_file}; only completed selection artifacts are accepted")
    parser.add_argument("--cache", type=Path, default=ROOT/"data/processed/sabdab_temporal_surface.pt")
    parser.add_argument("--split", type=Path, default=ROOT/"results/sabdab_temporal_split.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/external_development.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace earlier external development results")
    torch.set_num_threads(2)
    frozen_split = json.loads(args.split.read_text())
    bundle = torch.load(args.cache, weights_only=False, map_location="cpu")
    samples = development_samples(bundle, frozen_split)
    del bundle
    specifications = json.loads(args.spec.read_text())
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    encoder = load_upstream_encoder(upstream)
    result = dict(protocol="External DEVELOPMENT only; model selection evidence, not untouched confirmation",
                  inference_ids=[sample["id"] for sample in samples],
                  external_cache_sha256=digest(args.cache), external_split_sha256=digest(args.split),
                  specification_sha256=digest(args.spec), script_sha256=digest(__file__),
                  external_confirmation_evaluated=False, complete=False, runs=[])
    seen = set()
    training_cache_hash = digest(ROOT/"data/processed/asep_surface.pt")
    for specification in specifications:
        artifact_path = ROOT/specification["run_file"]
        artifact = json.loads(artifact_path.read_text())
        check_complete(artifact)
        if artifact["dataset_cache_sha256"] != training_cache_hash:
            raise ValueError("Selected training artifact used a different AsEP cache")
        for run in artifact["runs"]:
            identity = (specification["family"], run["variant"], run.get("objective", "bce"), run["seed"])
            if identity in seen:
                raise ValueError("Duplicate selected development checkpoint identity")
            seen.add(identity)
            model = make_model(specification["family"], artifact, run, encoder)
            checkpoint = ROOT/run["checkpoint"]
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            if sum(p.numel() for p in model.parameters()) != run["params"]:
                raise ValueError("Checkpoint parameter count differs from selection artifact")
            for sample in samples:
                seed = int(hashlib.sha256(sample["id"].encode()).hexdigest()[:8], 16)
                sample["propagation_permutation"] = torch.randperm(len(sample["x_g"]), generator=torch.Generator().manual_seed(seed))
            metrics = evaluate(model, samples, run["threshold"])
            result["runs"].append(dict(family=specification["family"], variant=run["variant"],
                                       objective=run.get("objective", "bce"), seed=run["seed"],
                                       training_artifact=str(artifact_path), training_artifact_sha256=digest(artifact_path),
                                       checkpoint_sha256=digest(checkpoint), as_ep_validation=run["val"],
                                       threshold=run["threshold"], params=run["params"], development=metrics))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
            print(specification["family"], run["variant"], run["seed"], "external dev AP", round(metrics["ap"], 4), flush=True)
    result["complete"] = True
    result["development_complexes"] = len(samples)
    result["development_complexes_without_positive_labels"] = sum(not bool(s["labels"]["y_g"].sum()) for s in samples)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
