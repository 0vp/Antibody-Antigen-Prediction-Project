"""One-shot inference from a root-created, hash-bound confirmation protocol.

This module never creates a protocol, extracts features, fits a model, selects a
checkpoint, or changes thresholds. Model/analysis imports occur only after source
and artifact verification. Real confirmation must be explicitly invoked by root;
development and synthetic tests do not invoke the actual confirmation dataset.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
COMMON_SOURCES = {
    "src/gnn_extensions/frozen_confirmation.py", "src/gnn_extensions/confirmation_analysis.py",
    "src/gnn_extensions/confirmation_alignment.py", "src/gnn_extensions/models.py",
    "src/gnn_extensions/asep_surface_models.py", "src/gnn_extensions/asep_surface_batch.py",
    "src/gnn_extensions/asep_batch.py", "src/gnn_extensions/asep_models.py", "src/gnn_extensions/residue_fusion.py"}
FAMILY_KWARGS = {
    "mpnn": {"dim", "initial_gate"},
    "surface": {"dim", "heads", "points_per_patch", "patch_layers", "fusion_identity_init"},
    "geometry_baseline": {"dim", "rbfs", "layers", "initial_gate"}}
INPUT_KEYS = ("id", "x_b", "x_g", "onehot_b", "onehot_g", "edge_index_b", "edge_index_g",
              "node_pos_b", "node_pos_g")
SURFACE_KEYS = ("pos", "normal", "x_native25", "owner", "patch_index", "patch_neighbors",
                "node_patch_index", "node_patch_weights")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_path(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError("Nonempty artifact path required")
    path = (Path(root)/value).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Confirmation artifacts must remain inside the declared workspace")
    return path


def checked_file(root, descriptor):
    if not isinstance(descriptor, dict) or not re.fullmatch(r"[0-9a-f]{64}", descriptor.get("sha256", "")):
        raise ValueError("Every frozen file requires a lowercase SHA256")
    path = local_path(root, descriptor.get("path"))
    if not path.is_file() or digest(path) != descriptor["sha256"]:
        raise ValueError(f"Frozen artifact missing or changed: {descriptor.get('path')}")
    return path


def nested(value, path):
    if not isinstance(path, list) or not path or any(not isinstance(key, str) for key in path):
        raise ValueError("Nonempty string-key metadata path required")
    try:
        for key in path:
            value = value[key]
    except (KeyError, TypeError) as error:
        raise ValueError("Frozen feature metadata path is missing") from error
    return value


def verify_protocol(protocol_path, expected_sha256, root=ROOT):
    root = Path(root).resolve()
    protocol_path = local_path(root, str(protocol_path))
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256) or digest(protocol_path) != expected_sha256:
        raise ValueError("Protocol bytes differ from root's supplied frozen SHA256")
    protocol = json.loads(protocol_path.read_text(encoding="utf8"))
    if (protocol.get("schema_version") != 1 or protocol.get("created_by") != "root"
            or protocol.get("frozen") is not True or protocol.get("example_only")):
        raise ValueError("Only a root-created frozen version1 protocol is accepted")
    try:
        date = datetime.fromisoformat(protocol["frozen_at_utc"].replace("Z", "+00:00"))
        if date.tzinfo is None:
            raise ValueError("Freeze timestamp needs an explicit timezone")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("A timezone-aware root freeze timestamp is required") from error
    seeds, identifiers = protocol["seeds"], protocol["confirmation_ids"]
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(seed) is not int for seed in seeds):
        raise ValueError("Exactly three explicitly declared unique training seeds required")
    if (len(identifiers) != 102 or len(set(identifiers)) != 102 or any(not isinstance(value, str) or not value for value in identifiers)
            or protocol["expected_confirmation_complexes"] != 102 or protocol["expected_confirmation_groups"] != 69):
        raise ValueError("This frozen cohort requires exactly102 unique confirmation IDs and69 groups")
    variants = protocol["variants"]
    if not variants or len({variant["name"] for variant in variants}) != len(variants):
        raise ValueError("Unique nonempty model variants required")
    sources = protocol["sources"]
    required = set(COMMON_SOURCES)
    for variant in variants:
        family = variant["family"]
        if family not in FAMILY_KWARGS or not isinstance(variant["model_kwargs"], dict):
            raise ValueError("Unknown family or invalid constructor kwargs")
        if set(variant["model_kwargs"])-FAMILY_KWARGS[family]:
            raise ValueError("Constructor includes undeclared/unsupported parameters")
        mode = variant["model_variant"]
        if family == "mpnn":
            required.add("src/gnn_extensions/mpnn_surface.py")
            if mode not in ("baseline", "capacity", "random", "pretrained"):
                raise ValueError("Unknown ProteinMPNN transfer mode")
        elif mode != "baseline":
            raise ValueError("Surface/PST and historical wrapper use the unchanged baseline constructor")
        if family == "geometry_baseline":
            required.add("src/gnn_extensions/geometry_surface.py")
        targets = set()
        for adapter in variant["adapters"]:
            target, width = adapter["target_key"], adapter["width"]
            if target in targets or not isinstance(adapter["source_key"], str):
                raise ValueError("Unique explicit adapter target/source required")
            targets.add(target)
            if not ((target == "x_g" and width == 480 and family in ("surface", "geometry_baseline"))
                    or (target in ("mpnn_random", "mpnn_pretrained") and width == 129 and family == "mpnn")):
                raise ValueError("Only frozen antigen x_g480 or ProteinMPNN129 adapters are allowed")
            if adapter["cache"] not in protocol["feature_caches"]:
                raise ValueError("Adapter references an undeclared feature cache")
        if family == "mpnn" and mode in ("random", "pretrained") and f"mpnn_{mode}" not in targets:
            raise ValueError("MPNN model requires its explicitly aligned frozen feature adapter")
    if not required.issubset(sources):
        raise ValueError("Protocol omits mandatory inference/analysis source dependencies")
    for source, sha in sources.items():
        checked_file(root, dict(path=source, sha256=sha))
    paths = {key: checked_file(root, protocol[key]) for key in ("data_cache", "split", "upstream_encoder")}
    for name, feature in protocol["feature_caches"].items():
        checked_file(root, feature)
        if feature["container"] not in ("features", "samples") or feature["ids"] not in ("test", "cohort"):
            raise ValueError("Feature cache container and exact ID policy must be explicit")
        requirements = feature["provenance_requirements"]
        values = [entry.get("equals") for entry in requirements]
        if protocol["data_cache"]["sha256"] not in values or protocol["split"]["sha256"] not in values:
            raise ValueError("Feature provenance must bind the frozen surface data and split hashes")
    names = {variant["name"] for variant in variants}
    expected = {(name, seed) for name in names for seed in seeds}
    observed = [(run["variant"], run["seed"]) for run in protocol["runs"]]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("Frozen checkpoint grid must contain every variant-by-seed pair exactly once")
    for run in protocol["runs"]:
        checked_file(root, run["checkpoint"])
        if type(run["params"]) is not int or run["params"] <= 0:
            raise ValueError("Frozen checkpoint parameter count required")
        if type(run["threshold"]) not in (int, float) or not math.isfinite(run["threshold"]) or not 0 <= run["threshold"] <= 1:
            raise ValueError("Every checkpoint requires its fixed development threshold")
    contrasts = protocol["contrasts"]
    if not contrasts or len({row["name"] for row in contrasts}) != len(contrasts):
        raise ValueError("Unique explicit predeclared primary contrasts required")
    for contrast in contrasts:
        if contrast["candidate"] not in names or contrast["reference"] not in names or contrast["candidate"] == contrast["reference"]:
            raise ValueError("Contrast must reference two distinct declared variants")
    settings = protocol["analysis"]
    if (settings["metric"] != "ap" or settings["bootstrap_draws"] != 5000 or settings["alpha"] != .05
            or settings["practical_delta"] != .02 or type(settings["bootstrap_seed"]) is not int):
        raise ValueError("Primary analysis is AP,5000 draws,alpha.05,practical reference+.02")
    outputs = [local_path(root, protocol["output"][key]) for key in ("attempt", "predictions", "summary")]
    protected = {protocol_path, *paths.values(), *(local_path(root, path) for path in sources),
                 *(local_path(root, run["checkpoint"]["path"]) for run in protocol["runs"]),
                 *(local_path(root, value["path"]) for value in protocol["feature_caches"].values())}
    if len(set(outputs)) != 3 or set(outputs) & protected:
        raise ValueError("Confirmation output paths must be distinct from every frozen input")
    split = json.loads(paths["split"].read_text(encoding="utf8"))
    verify_split(protocol, split)
    return protocol, split


def verify_split(protocol, split):
    values = split["split"]
    if set(values) != {"dev", "test"} or values["test"] != protocol["confirmation_ids"]:
        raise ValueError("Protocol must enumerate the exact frozen ordered confirmation split")
    combined = values["dev"]+values["test"]
    if len(combined) != len(set(combined)) or not values["dev"]:
        raise ValueError("Development and confirmation IDs overlap or duplicate")
    groups = split["all_id_to_group"]
    if set(groups) != set(combined) or any(not isinstance(value, str) or not value for value in groups.values()):
        raise ValueError("Every cohort ID needs exactly one frozen sequence group")
    heldout = {groups[identifier] for identifier in values["test"]}
    if len(heldout) != 69 or heldout & {groups[identifier] for identifier in values["dev"]}:
        raise ValueError("Confirmation needs69 exact-antigen groups disjoint from development")


def confirmation_samples(bundle, protocol, split):
    samples = bundle["samples"]
    byid = {sample["id"]: sample for sample in samples}
    if len(byid) != len(samples) or set(byid) != set(split["split"]["dev"]+split["split"]["test"]):
        raise ValueError("Surface cache differs from the complete frozen external cohort")
    # Only identifiers of other examples are inspected. Their labels/features
    # never leave this selector or enter a model/metric function.
    return [byid[identifier] for identifier in protocol["confirmation_ids"]]


def load_feature_caches(protocol, split, root):
    output = {}
    for name, descriptor in protocol["feature_caches"].items():
        path = checked_file(root, descriptor)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if digest(path) != descriptor["sha256"]:
            raise ValueError("Feature cache changed while loading")
        features = payload[descriptor["container"]]
        expected_ids = set(split["split"]["test"] if descriptor["ids"] == "test" else split["all_id_to_group"])
        if set(features) != expected_ids:
            raise ValueError("Frozen feature cache does not match its exact ID policy")
        for requirement in descriptor["provenance_requirements"]:
            if nested(payload, requirement["path"]) != requirement["equals"]:
                raise ValueError("Feature cache provenance differs from the frozen source cohort")
        alignment = nested(payload, descriptor["alignment_path"])
        if set(alignment) != expected_ids:
            raise ValueError("Feature alignment metadata must cover the exact cache IDs")
        output[name] = dict(features=features, alignment=alignment)
    return output


def prepare_inputs(sample, variant, features):
    from .confirmation_alignment import node_alignment
    values = {key: sample[key] for key in INPUT_KEYS if key in sample}
    for surface in ("ab_surface", "ag_surface"):
        values[surface] = {key: sample[surface][key] for key in SURFACE_KEYS if key in sample[surface]}
    for partner, width in (("b", 512), ("g", 480)):
        tensor = values[f"x_{partner}"]
        if tensor.dtype != torch.float32 or tensor.ndim != 2 or tensor.shape[1] != width or not len(tensor) or not torch.isfinite(tensor).all():
            raise ValueError("Frozen partner sequence features must be nonempty finite float32 matrices")
    expected_alignment = node_alignment(sample) if variant["adapters"] else None
    for adapter in variant["adapters"]:
        source = features[adapter["cache"]]
        identifier = sample["id"]
        if source["alignment"][identifier] != expected_alignment:
            raise ValueError("Frozen feature sequence/position row alignment differs from the surface nodes")
        vector = source["features"][identifier][adapter["source_key"]]
        if (not isinstance(vector, torch.Tensor) or vector.dtype != torch.float32
                or vector.shape != (len(values["x_g"]), adapter["width"]) or not torch.isfinite(vector).all()):
            raise ValueError("Frozen feature adapter has incompatible rows,width,dtype or nonfinite values")
        values[adapter["target_key"]] = vector.detach()
    return values


def make_model(variant, encoder):
    family, mode, kwargs = variant["family"], variant["model_variant"], variant["model_kwargs"]
    if family == "mpnn":
        from .mpnn_surface import MPNNSurfaceModel
        return MPNNSurfaceModel(encoder, mode, **kwargs)
    if family == "surface":
        from .asep_surface_models import SurfSurfaceModel
        return SurfSurfaceModel(encoder, mode, **kwargs)
    if family == "geometry_baseline":
        from .geometry_surface import GeometrySurfaceModel
        return GeometrySurfaceModel(encoder, mode, **kwargs)
    raise ValueError("Unknown frozen model constructor")


def write_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    temporary.replace(path)


def claim_attempt(path, protocol_sha256):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(status="running", protocol_sha256=protocol_sha256,
                   started_at_utc=datetime.now(timezone.utc).isoformat())
    with path.open("x", encoding="utf8") as stream:
        json.dump(receipt, stream, indent=2)
    return receipt


def run_confirmation(protocol_path, expected_sha256, root=ROOT, _model_factory=None):
    root = Path(root).resolve()
    protocol, split = verify_protocol(protocol_path, expected_sha256, root)
    outputs = {key: local_path(root, value) for key, value in protocol["output"].items()}
    if any(path.exists() or path.with_suffix(path.suffix+".tmp").exists() for path in outputs.values()):
        raise FileExistsError("Existing attempt/evidence blocks replay or replacement")
    # No fitting modules are imported. Checkpoints/features and every constructor
    # are preflighted before claiming the one-shot attempt or making predictions.
    from .confirmation_analysis import aggregate_rows, analyze, metric_row
    from .models import load_upstream_encoder
    torch.set_num_threads(1)
    data_path = checked_file(root, protocol["data_cache"])
    bundle = torch.load(data_path, map_location="cpu", weights_only=False)
    if digest(data_path) != protocol["data_cache"]["sha256"]:
        raise ValueError("Surface cache changed while loading")
    samples = confirmation_samples(bundle, protocol, split)
    del bundle
    feature_caches = load_feature_caches(protocol, split, root)
    prepared = {variant["name"]: [prepare_inputs(sample, variant, feature_caches) for sample in samples]
                for variant in protocol["variants"]}
    encoder = None if _model_factory is not None else load_upstream_encoder(checked_file(root, protocol["upstream_encoder"]))
    variants = {variant["name"]: variant for variant in protocol["variants"]}
    models = []
    for selected in protocol["runs"]:
        model = (_model_factory or make_model)(variants[selected["variant"]], encoder)
        checkpoint = checked_file(root, selected["checkpoint"])
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if digest(checkpoint) != selected["checkpoint"]["sha256"]:
            raise ValueError("Checkpoint changed while loading")
        model.load_state_dict(state, strict=True)
        if sum(parameter.numel() for parameter in model.parameters()) != selected["params"]:
            raise ValueError("Checkpoint parameter count differs from frozen selection")
        model.eval().requires_grad_(False)
        models.append((selected, model))
    receipt = claim_attempt(outputs["attempt"], expected_sha256)
    result = dict(protocol="Frozen one-shot external confirmation; no fitting or selection",
                  protocol_sha256=expected_sha256, complete=False, confirmation_evaluated=False,
                  inference_ids=protocol["confirmation_ids"], torch_threads=torch.get_num_threads(),
                  runtime_torch_version=torch.__version__, source_sha256=protocol["sources"],
                  data_cache_sha256=protocol["data_cache"]["sha256"], split_sha256=protocol["split"]["sha256"],
                  feature_cache_sha256={name: value["sha256"] for name, value in protocol["feature_caches"].items()}, runs=[])
    try:
        for selected, model in models:
            started = time.perf_counter()
            rows = []
            receipt.update(active_variant=selected["variant"], active_seed=selected["seed"], completed_complexes_current_run=0)
            write_atomic(outputs["attempt"], receipt)
            with torch.inference_mode():
                for sample, values in zip(samples, prepared[selected["variant"]]):
                    logits = model(values)["node"]
                    if logits.shape != (len(values["x_g"]),) or not torch.isfinite(logits).all():
                        raise ValueError("Model returned nonfinite or misaligned confirmation logits")
                    rows.append(metric_row(sample["id"], sample["labels"]["y_g"].cpu().numpy(),
                                           logits.sigmoid().cpu().numpy(), selected["threshold"]))
                    receipt["completed_complexes_current_run"] = len(rows)
            result["runs"].append(dict(variant=selected["variant"], family=variants[selected["variant"]]["family"],
                seed=selected["seed"], params=selected["params"], threshold=selected["threshold"],
                checkpoint_sha256=selected["checkpoint"]["sha256"], metrics=aggregate_rows(rows),
                per_complex=rows, seconds=time.perf_counter()-started))
            write_atomic(outputs["predictions"], result)
        verify_protocol(protocol_path, expected_sha256, root)
        result.update(complete=True, confirmation_evaluated=True)
        summary = analyze(protocol, result, split, expected_sha256)
        write_atomic(outputs["predictions"], result)
        write_atomic(outputs["summary"], summary)
        receipt.update(status="complete", finished_at_utc=datetime.now(timezone.utc).isoformat(),
                       prediction_sha256=digest(outputs["predictions"]), summary_sha256=digest(outputs["summary"]))
        write_atomic(outputs["attempt"], receipt)
        return result, summary
    except Exception as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}",
                       finished_at_utc=datetime.now(timezone.utc).isoformat(), completed_model_runs=len(result["runs"]))
        write_atomic(outputs["attempt"], receipt)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True, help="Exact SHA recorded by root when freezing the protocol")
    parser.add_argument("--verify-only", action="store_true", help="Verify frozen file hashes and split metadata without loading data or making predictions")
    args = parser.parse_args()
    if args.verify_only:
        verify_protocol(args.protocol, args.protocol_sha256)
        print("Frozen protocol and file hashes verified; no data loaded and no predictions made.")
        return
    _, summary = run_confirmation(args.protocol, args.protocol_sha256)
    print(json.dumps({key: summary[key] for key in ("confirmation_complexes", "sequence_clusters", "variants", "contrasts")}, indent=2))


if __name__ == "__main__":
    main()
