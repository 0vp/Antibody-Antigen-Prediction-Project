"""Completed single-thread native modality/control models on DEVELOPMENT only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .asep_experiment import evaluate
from .external_development import development_samples, digest
from .native_ca import native_ca_features
from .native_ca_control import build_model
from .native_ca_control_experiment import paired_ap

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT/"results/native_ca_control_replications.json")
    parser.add_argument("--protocol", type=Path, default=ROOT/"results/native_ca_control_protocol.json")
    parser.add_argument("--cache", type=Path, default=ROOT/"data/processed/sabdab_temporal_surface.pt")
    parser.add_argument("--split", type=Path, default=ROOT/"results/sabdab_temporal_split.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/native_ca_control_external_development.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace earlier development replication results")
    artifact = json.loads(args.runs.read_text())
    protocol = json.loads(args.protocol.read_text())
    if not artifact.get("complete") or artifact["protocol_sha256"] != digest(args.protocol):
        raise ValueError("Completed exact predeclared training protocol required")
    expected = {(cell["variant"], cell["seed"]) for cell in protocol["cells"]}
    observed = [(run["variant"], run["seed"]) for run in artifact["runs"]]
    if len(set(observed)) != len(observed) or set(observed) != expected:
        raise ValueError("Incomplete or duplicated replication/control grid")
    if artifact["config"] != protocol["config"] or artifact["hashes"] != protocol["hashes"]:
        raise ValueError("Saved training grid differs from predeclared protocol")
    if any(digest(ROOT/path) != sha for path, sha in artifact["hashes"].items()):
        raise ValueError("Source changed since native replication training")
    if artifact["dataset_cache_sha256"] != digest(ROOT/"data/processed/asep_surface.pt"):
        raise ValueError("Training cache changed since native replication training")
    if artifact.get("external_confirmation_evaluated") or any("test" in run for run in artifact["runs"]):
        raise ValueError("Native training artifact must exclude confirmation")
    config = artifact["config"]
    torch.set_num_threads(config["torch_threads"])
    split = json.loads(args.split.read_text())
    bundle = torch.load(args.cache, map_location="cpu", weights_only=False)
    samples = development_samples(bundle, split)
    del bundle
    for sample in samples:
        for partner in ("b", "g"):
            sample[f"native_ca_{partner}"] = native_ca_features(sample, partner)
    result = dict(protocol="Predeclared single-thread native/PLM graph and matched-control external DEVELOPMENT only",
                  inference_ids=[sample["id"] for sample in samples], development_complexes=len(samples),
                  external_confirmation_evaluated=False, complete=False, torch_threads=config["torch_threads"],
                  training_artifact_sha256=digest(args.runs), protocol_sha256=digest(args.protocol),
                  external_cache_sha256=digest(args.cache), external_split_sha256=digest(args.split),
                  script_sha256=digest(__file__),
                  shared_development_selector_sha256=digest(Path(__file__).with_name("external_development.py")),
                  threshold_policy="AsEP inner-validation threshold unchanged; no external threshold fitting",
                  limitations=["Standalone residue architecture, not SurfBind reproduction",
                               "Hybrid graph vs PLM graph uses three paired seeds; hybrid nodewise control is seed7 only",
                               "Historical two-thread seed7 results excluded entirely from this artifact",
                               "Development cohort can guide later decisions; no confirmation claim"], runs=[])
    for run in artifact["runs"]:
        checkpoint = ROOT/run["checkpoint"]
        checkpoint_hash = digest(checkpoint)
        if checkpoint_hash != run["checkpoint_sha256"]:
            raise ValueError("Checkpoint differs from digest saved immediately after training")
        model = build_model(run["variant"], run["seed"], config["dim"], config["layers"])
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        if digest(checkpoint) != checkpoint_hash:
            raise ValueError("Checkpoint changed during loading")
        if sum(parameter.numel() for parameter in model.parameters()) != run["params"]:
            raise ValueError("Checkpoint parameter count differs from training artifact")
        metrics = evaluate(model, samples, run["threshold"])
        result["runs"].append(dict(variant=run["variant"], seed=run["seed"], params=run["params"],
                                   checkpoint_sha256=checkpoint_hash, best_epoch=run["best_epoch"],
                                   threshold=run["threshold"], as_ep_validation=run["val"], development=metrics))
        result["paired_development_ap"] = paired_ap(result["runs"], split["all_id_to_group"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        print(run["variant"], run["seed"], "external dev AP", round(metrics["ap"], 4), flush=True)
    result["summary"] = {}
    for variant in sorted({run["variant"] for run in result["runs"]}):
        rows = [run for run in result["runs"] if run["variant"] == variant]
        result["summary"][variant] = dict(seeds=[run["seed"] for run in rows], params=rows[0]["params"],
            **{metric: dict(mean=float(np.mean([run["development"][metric] for run in rows])),
                            std=float(np.std([run["development"][metric] for run in rows], ddof=1)) if len(rows) > 1 else None)
               for metric in ("ap", "f1", "auc", "mcc")})
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
