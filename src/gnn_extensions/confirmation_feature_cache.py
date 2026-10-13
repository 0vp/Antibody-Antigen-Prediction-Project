"""Label-free confirmation backbone/ProteinMPNN extraction, without predictions.

This prepares fixed inputs only. It imports no training or evaluation routine,
does not inspect labels, and does not choose a task model or checkpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .inner_split import digest
from .mpnn_features import backbone_array, extract_pair, load_encoders
from .protein_backbone_cache import record
from .sabdab_temporal_surface import inputs as temporal_inputs, load_pair

ROOT = Path(__file__).resolve().parents[2]


def coordinate_records(bundle, split):
    """Return only identifiers, selected sequence positions and antigen CA."""
    groups = split["split"]
    if set(groups) != {"dev", "test"} or set(groups["dev"]) & set(groups["test"]):
        raise ValueError("Invalid frozen development/confirmation split")
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    if len(byid) != len(bundle["samples"]) or set(byid) != set(groups["dev"] + groups["test"]):
        raise ValueError("External cohort mismatch")
    return {identifier: dict(id=identifier,
                            seqpos_g=byid[identifier]["seqpos_g"],
                            node_pos_g=byid[identifier]["node_pos_g"])
            for identifier in groups["test"]}


def main():
    torch.set_num_threads(1)
    backbone_path = ROOT / "data/processed/protein_backbone_confirmation.pt"
    feature_path = ROOT / "data/processed/mpnn_confirmation.pt"
    manifest_path = ROOT / "results/confirmation_feature_manifest.json"
    protocol_path = ROOT / "results/confirmation_feature_extraction_protocol.json"
    paths_out = [backbone_path, feature_path, manifest_path, protocol_path]
    if any(path.exists() for path in paths_out):
        raise FileExistsError("Refusing to replace frozen confirmation inputs")
    external_cache = ROOT / "data/processed/sabdab_temporal_surface.pt"
    split_path = ROOT / "results/sabdab_temporal_split.json"
    repository = ROOT / "tmp/reference-proteinmpnn"
    weights = repository / "vanilla_model_weights/v_48_020.pt"
    sources = [Path(__file__), ROOT / "src/gnn_extensions/mpnn_features.py",
               ROOT / "src/gnn_extensions/protein_backbone_cache.py",
               ROOT / "src/gnn_extensions/asep_surface_data.py",
               ROOT / "src/gnn_extensions/sabdab_temporal_surface.py",
               ROOT / "src/gnn_extensions/data.py", repository / "protein_mpnn_utils.py", weights]
    paths, metadata = temporal_inputs(ROOT)
    sources.extend(paths.values())
    protocol = dict(
        protocol="Fixed label-free confirmation input extraction, no task inference or model selection",
        external_cache_sha256=digest(external_cache), external_split_sha256=digest(split_path),
        sources={str(path): digest(path) for path in sources}, threads=1,
        expected_count=102, encoder="Official ProteinMPNN v_48_020 antigen-only N/CA/C/O encoder",
        random_encoder_seed=20261013, feature_dimension=129,
        missing_backbone="zero encoder vector and presenceflag0; never exclude an example",
        includes_labels=False, includes_antibody_coordinates=False, task_predictions=False,
        selection="No task checkpoint is selected by this extraction; fixed method matches inner/development cache")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf8")
    split = json.loads(split_path.read_text())
    samples = coordinate_records(torch.load(external_cache, map_location="cpu", weights_only=False), split)
    if len(samples) != protocol["expected_count"]:
        raise ValueError("Unexpected confirmation count")
    module, encoders = load_encoders(repository, weights)
    backbones, features, diagnostics = {}, {}, []
    for identifier, sample in samples.items():
        job = metadata["sequence_jobs"][identifier]
        path = ROOT / "data/raw/sabdab_temporal/structures" / f"{identifier}.cif"
        partners = load_pair(path, metadata["candidates"][identifier], metadata["mapping_audit"][identifier], job)
        observed, positions = partners["ag"]
        backbone = backbone_array(observed, positions, len(job["antigen_sequence"]))
        backbones[identifier] = record(job["antigen_sequence"], backbone, sample["seqpos_g"], sample["node_pos_g"])
        features[identifier], row = extract_pair(module, encoders, backbone, sample["seqpos_g"], sample["node_pos_g"])
        diagnostics.append(dict(id=identifier, structure_sha256=digest(path), **row))
        if len(features) % 20 == 0:
            print("label-free confirmation antigen inputs", len(features), flush=True)
    if set(features) != set(split["split"]["test"]) or set(backbones) != set(features):
        raise ValueError("Incomplete confirmation inputs")
    provenance = dict(**protocol, extraction_protocol_sha256=digest(protocol_path), rows=diagnostics)
    torch.save(dict(samples=backbones, provenance=provenance), backbone_path)
    torch.save(dict(features=features, provenance=provenance), feature_path)
    manifest = dict(**provenance, backbone_cache_sha256=digest(backbone_path),
                    mpnn_feature_cache_sha256=digest(feature_path), complete=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Saved", len(features), "label-free confirmation input records; no task predictions", flush=True)


if __name__ == "__main__":
    main()
