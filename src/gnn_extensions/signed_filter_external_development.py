"""Completed signed-filter checkpoints on external DEVELOPMENT only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .asep_experiment import evaluate
from .external_development import development_samples, digest
from .models import load_upstream_encoder
from .signed_filters import SignedSurfaceModel, degree_matched_permutation
from .signed_filter_experiment import paired_ap

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT/"results/signed_filter_grouped_validation_7.json")
    parser.add_argument("--protocol", type=Path, default=ROOT/"results/signed_filter_protocol.json")
    parser.add_argument("--cache", type=Path, default=ROOT/"data/processed/sabdab_temporal_surface.pt")
    parser.add_argument("--split", type=Path, default=ROOT/"results/sabdab_temporal_split.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/signed_filter_external_development.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace earlier signed-filter development results")
    artifact, protocol = json.loads(args.runs.read_text()), json.loads(args.protocol.read_text())
    if not artifact.get("complete") or artifact["protocol_sha256"] != digest(args.protocol):
        raise ValueError("Completed exact predeclared signed-filter protocol required")
    config = artifact["config"]
    expected = {(variant, seed) for variant in config["variants"] for seed in config["seeds"]}
    observed = [(run["variant"], run["seed"]) for run in artifact["runs"]]
    if len(set(observed)) != len(observed) or set(observed) != expected:
        raise ValueError("Incomplete or duplicated signed-filter development grid")
    if config != protocol["config"] or artifact["hashes"] != protocol["hashes"]:
        raise ValueError("Saved signed-filter source/configuration differs from protocol")
    if any(digest(ROOT/path) != sha for path, sha in artifact["hashes"].items()):
        raise ValueError("Source changed since signed-filter training")
    if artifact["dataset_cache_sha256"] != digest(ROOT/"data/processed/asep_surface.pt"):
        raise ValueError("Training cache changed since signed-filter training")
    if artifact.get("external_confirmation_evaluated") or any("test" in run for run in artifact["runs"]):
        raise ValueError("Training artifact must exclude confirmation")
    if any(run["batch_schedule_sha256"] != artifact["schedule_sha256"][str(run["seed"])] for run in artifact["runs"]):
        raise ValueError("Model training batch schedules differed")
    torch.set_num_threads(1)
    split = json.loads(args.split.read_text())
    bundle = torch.load(args.cache, map_location="cpu", weights_only=False)
    samples = development_samples(bundle, split)
    del bundle
    for sample in samples:
        sample["signed_filter_permutation_g"] = degree_matched_permutation(sample["edge_index_g"], len(sample["x_g"]), sample["id"])
    encoder = load_upstream_encoder(ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py")
    result = dict(protocol="Signed prediction-space graph filters on external DEVELOPMENT only; not confirmation",
                  inference_ids=[sample["id"] for sample in samples], development_complexes=len(samples),
                  external_confirmation_evaluated=False, complete=False, torch_threads=1,
                  training_artifact_sha256=digest(args.runs), protocol_sha256=digest(args.protocol),
                  external_cache_sha256=digest(args.cache), external_split_sha256=digest(args.split),
                  script_sha256=digest(__file__),
                  shared_development_selector_sha256=digest(Path(__file__).with_name("external_development.py")),
                  threshold_policy="AsEP inner-validation threshold unchanged; no external threshold fitting",
                  control="Within exact degree-class relabeling; FAG original lengths carried with edges",
                  limitations=["Single-seed exploratory development; not independent confirmation",
                               "Scalar-logit adaptations of signed filters, not full GPR-GNN/FAGCN reproductions",
                               "Four predeclared contrasts; displayed95% intervals are exploratory and unadjusted"], runs=[])
    for run in artifact["runs"]:
        checkpoint = ROOT/run["checkpoint"]
        checkpoint_hash = digest(checkpoint)
        if checkpoint_hash != run["checkpoint_sha256"]:
            raise ValueError("Checkpoint differs from digest saved after training")
        model = SignedSurfaceModel(encoder, run["variant"], config["dim"], config["order"])
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if digest(checkpoint) != checkpoint_hash:
            raise ValueError("Checkpoint changed during loading")
        if sum(parameter.numel() for parameter in model.parameters()) != run["params"]:
            raise ValueError("Checkpoint parameter count differs from training artifact")
        metrics = evaluate(model, samples, run["threshold"])
        result["runs"].append(dict(variant=run["variant"], seed=run["seed"], params=run["params"],
                                   checkpoint_sha256=checkpoint_hash, best_epoch=run["best_epoch"],
                                   threshold=run["threshold"], as_ep_validation=run["val"], development=metrics,
                                   learned_filter_parameters=run["learned_filter_parameters"]))
        result["paired_development_ap"] = paired_ap(result["runs"], split["all_id_to_group"], "development")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        print(run["variant"], run["seed"], "external dev AP", round(metrics["ap"], 4), flush=True)
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
