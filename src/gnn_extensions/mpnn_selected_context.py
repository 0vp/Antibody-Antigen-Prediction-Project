"""Development-only ablation: remove antigen residues absent from surface nodes.

The official encoder and all selected residue identities/order remain fixed.
Original full-sequence positions are retained in edge positional features.
This is a mechanism ablation, not a new candidate selected on development AP.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .inner_split import digest
from .mpnn_features import load_encoders

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def encode_selected(module, model, backbone, selected):
    selected = torch.as_tensor(selected, dtype=torch.long)
    if selected.ndim != 1 or len(selected.unique()) != len(selected) or not len(selected):
        raise ValueError("Unique selected full-sequence positions required")
    backbone = backbone[selected]
    present = torch.isfinite(backbone).all(-1).all(-1)
    if not present.any():
        raise ValueError("No complete selected antigen backbone")
    origin = backbone[present, 1].mean(0)
    x = torch.nan_to_num(backbone-origin, nan=0.)[None]
    mask = present.float()[None]
    # Preserve full-sequence separation; selected-node ordinals are incorrect.
    position = selected[None]
    chain = torch.ones_like(position)
    edges, index = model.features(x, mask, position, chain)
    nodes = torch.zeros(edges.shape[:2]+(edges.shape[-1],))
    edges = model.W_e(edges)
    attend = module.gather_nodes(mask[..., None], index).squeeze(-1)*mask[..., None]
    for layer in model.encoder_layers:
        nodes, edges = layer(nodes, edges, index, mask, attend)
    result = torch.cat([nodes[0], present.float()[:, None]], -1)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite selected-node structural feature")
    return result


def main():
    torch.set_num_threads(1)
    backbone_path = ROOT/"data/processed/protein_backbone_inner_development.pt"
    full_feature_path = ROOT/"data/processed/mpnn_inner_development.pt"
    output = ROOT/"data/processed/mpnn_selected_inner_development.pt"
    protocol_path = ROOT/"results/mpnn_selected_context_protocol.json"
    manifest_path = ROOT/"results/mpnn_selected_context_manifest.json"
    if any(path.exists() for path in (output, protocol_path, manifest_path)):
        raise FileExistsError("Refusing to replace an ablation")
    backbone = torch.load(backbone_path, weights_only=False, map_location="cpu")
    original = torch.load(full_feature_path, weights_only=False, map_location="cpu")
    inner = json.loads((ROOT/"results/asep_inner_antigen_split.json").read_text())["split"]
    external = json.loads((ROOT/"results/sabdab_temporal_split.json").read_text())["split"]
    ids = inner["train"]+inner["val"]+external["dev"]
    if set(backbone["samples"]) != set(ids) or set(original["features"]) != set(ids) or set(ids) & set(external["test"]):
        raise ValueError("Only exact inner/development cohorts permitted")
    repository = ROOT/"tmp/reference-proteinmpnn"
    weights = repository/"vanilla_model_weights/v_48_020.pt"
    sources = [Path(__file__), ROOT/"src/gnn_extensions/mpnn_features.py", repository/"protein_mpnn_utils.py", weights]
    protocol = dict(protocol="Development-only selected-surface-node structural context ablation",
        backbone_cache_sha256=digest(backbone_path), full_feature_cache_sha256=digest(full_feature_path),
        sources={str(path): digest(path) for path in sources},
        method="Use only selected antigen backbone nodes, preserve original full-sequence indices, rederive official k48 neighborhoods",
        training=dict(epochs=24, seeds=[7,17,27], variants=["pretrained"], threads=1,
                      driver="unchanged mpnn_surface_experiment.py", matched_full_runs="results/mpnn_surface_long_{seed}.json"),
        interpretation="Descriptive mechanism ablation; does not select a replacement model or tune confirmation",
        external_confirmation_processed=False)
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf8")
    module, encoders = load_encoders(repository, weights)
    features = {}
    for identifier in ids:
        row = backbone["samples"][identifier]
        features[identifier] = {name: encode_selected(module, model, row["backbone_g"], row["node_seqindex_g"])
                                for name, model in encoders.items()}
        if len(features) % 200 == 0:
            print("Selected-surface-node context ablation features", len(features), flush=True)
    provenance = dict(original["provenance"], context_ablation=protocol,
                      context_ablation_protocol_sha256=digest(protocol_path))
    torch.save(dict(features=features, provenance=provenance), output)
    manifest_path.write_text(json.dumps(dict(**protocol, feature_cache_sha256=digest(output), complete=True), indent=2), encoding="utf8")
    print("Saved", len(features), "selected-context ablation features; no confirmation", flush=True)


if __name__ == "__main__":
    main()
