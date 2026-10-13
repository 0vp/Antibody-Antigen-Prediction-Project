"""Fixed label-free PST confirmation inputs, with no task inference/selection.

Uses the already frozen development extractor and all three predeclared arms.
Only antigen backbone/sequence, AA identities and sequence positions are read.
No epitope labels, antibody coordinates, task checkpoints, logits or metrics.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import torch

from .bind_feature_alignment import alignment_record
from .inner_split import digest
from .pst_features import ARMS, CHECKPOINT_SHA256, REFERENCE_COMMIT, extract_record, load_reference

ROOT = Path(__file__).resolve().parents[2]


def identity_records(bundle, frozen_split):
    """Whitelisted identity/order receipts; labels cannot leave this helper."""
    split = frozen_split["split"]
    if set(split) != {"dev", "test"} or set(split["dev"]) & set(split["test"]):
        raise ValueError("Malformed frozen external split")
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    if len(byid) != len(bundle["samples"]) or set(byid) != set(split["dev"]+split["test"]):
        raise ValueError("External identities differ from the frozen cohort")
    return {identifier: dict(onehot_g=byid[identifier]["onehot_g"], seqpos_g=byid[identifier]["seqpos_g"])
            for identifier in split["test"]}


def main():
    backbone_path = ROOT/"data/processed/protein_backbone_confirmation.pt"
    output = ROOT/"data/processed/pst_confirmation_aligned.pt"
    protocol_path = ROOT/"results/pst_confirmation_feature_extraction_protocol.json"
    manifest_path = ROOT/"results/pst_confirmation_feature_manifest.json"
    if any(path.exists() for path in (output, protocol_path, manifest_path)):
        raise FileExistsError("Refusing to replace frozen confirmation inputs")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    parent_manifest = json.loads((ROOT/"results/confirmation_feature_manifest.json").read_text())
    if not parent_manifest["complete"] or parent_manifest["backbone_cache_sha256"] != digest(backbone_path):
        raise ValueError("Label-free confirmation backbone cache lacks matching provenance")
    if parent_manifest["includes_labels"] or parent_manifest["task_predictions"]:
        raise ValueError("Expected unsupervised confirmation input preparation only")
    development_protocol_path = ROOT/"results/pst_inner_development_extraction_protocol.json"
    development_protocol = json.loads(development_protocol_path.read_text())
    if any(digest(ROOT/path) != sha for path, sha in development_protocol["hashes"].items()):
        raise ValueError("Frozen PST development extraction sources changed")
    backbone_bundle = torch.load(backbone_path, weights_only=False, map_location="cpu")
    backbones = backbone_bundle["samples"]
    external_cache = ROOT/"data/processed/sabdab_temporal_surface.pt"
    split_path = ROOT/"results/sabdab_temporal_split.json"
    split = json.loads(split_path.read_text())
    ids = split["split"]["test"]
    if set(backbones) != set(ids) or len(ids) != 102:
        raise ValueError("Exact frozen102 confirmation input cohort required")
    identities = identity_records(torch.load(external_cache, weights_only=False, map_location="cpu"), split)
    alignment = {identifier: alignment_record(row["sequence_g"], row["node_seqindex_g"],
                       identities[identifier]["onehot_g"], identities[identifier]["seqpos_g"])
                 for identifier, row in backbones.items()}
    del identities
    sources = [Path(__file__), ROOT/"src/gnn_extensions/pst_features.py", ROOT/"src/gnn_extensions/bind_feature_alignment.py",
               ROOT/"src/gnn_extensions/data.py", ROOT/"src/gnn_extensions/inner_split.py"]
    sources.extend(sorted((ROOT/"tmp/reference-pst/pst").glob("*.py")))
    protocol = dict(protocol="Frozen label-free PST confirmation feature preparation, no task inference or selection",
                    confirmation_ids=ids, expected_count=102, arms=list(ARMS),
                    official_repo_commit=REFERENCE_COMMIT, checkpoint_sha256=CHECKPOINT_SHA256,
                    development_extraction_protocol_sha256=digest(development_protocol_path),
                    backbone_cache_sha256=digest(backbone_path), external_cache_sha256=digest(external_cache),
                    external_split_sha256=digest(split_path), source_hashes={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
                    threads=1, interop_threads=1, deterministic_algorithms=True, dtype="float32",
                    graph_and_controls=development_protocol["graph"], controls=development_protocol["controls"],
                    selected_node_alignment=alignment, includes_labels=False, includes_antibody_coordinates=False,
                    task_predictions=False, checkpoint_selection=False, task_model_training=False)
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf8")
    manifest = dict(protocol_sha256=digest(protocol_path), complete=False, processed=0,
                    includes_labels=False, task_predictions=False)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Frozen label-free PST confirmation input protocol", digest(protocol_path), flush=True)
    model, calls = load_reference()
    features = {}
    started = time.perf_counter()
    for identifier in ids:
        features[identifier] = extract_record(model, backbones[identifier])
        if len(features) % 20 == 0:
            manifest.update(processed=len(features), seconds=time.perf_counter()-started)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
            print("Label-free PST confirmation input records", len(features), "of102", flush=True)
    provenance = dict(protocol="Fixed unsupervised PST inputs; no task inference or selection", alignment=alignment,
                      extraction_protocol_sha256=digest(protocol_path), checkpoint_sha256=CHECKPOINT_SHA256,
                      source_hashes=protocol["source_hashes"], backbone_cache_sha256=digest(backbone_path),
                      external_cache_sha256=digest(external_cache), external_split_sha256=digest(split_path),
                      development_extraction_protocol_sha256=digest(development_protocol_path), arms=list(ARMS),
                      includes_labels=False, includes_antibody_coordinates=False, task_predictions=False)
    torch.save(dict(features=features, provenance=provenance), output)
    manifest.update(complete=True, processed=len(features), cache_sha256=digest(output), seconds=time.perf_counter()-started,
                    native_scatter_calls=calls, provenance=provenance)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Saved102 fixed PST input representations for3 conditions; no task predictions", flush=True)


if __name__ == "__main__":
    main()
