"""Bind a NEW feature cache to explicit selected-residue sequence/order hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .data import AA
from .inner_split import digest

ROOT = Path(__file__).resolve().parents[2]


def alignment_record(sequence, indices, onehot, expected_indices):
    indices = torch.as_tensor(indices, dtype=torch.long)
    if not torch.equal(indices, expected_indices.long()):
        raise ValueError("Backbone and surface sequence positions disagree")
    if onehot.shape != (len(indices), 20) or not torch.equal(onehot, torch.nn.functional.one_hot(onehot.argmax(-1), 20).to(onehot.dtype)):
        raise ValueError("Selected surface residues require exact amino-acid onehot20")
    selected = "".join(sequence[int(index)] for index in indices)
    surface = "".join(AA[int(index)] for index in onehot.argmax(-1))
    if selected != surface:
        raise ValueError("Backbone and surface residue identities/order disagree")
    return dict(node_sequence_sha256=hashlib.sha256(selected.encode()).hexdigest(),
                seqpos_sha256=hashlib.sha256(json.dumps(indices.tolist(), separators=(",", ":")).encode()).hexdigest(),
                nodes=len(indices))


def bind(features, backbones, surface_samples):
    if set(features) != set(backbones) or set(features) != set(surface_samples):
        raise ValueError("Feature/backbone/surface cohorts differ")
    alignment = {}
    for identifier, row in backbones.items():
        sample = surface_samples[identifier]
        alignment[identifier] = alignment_record(row["sequence_g"], row["node_seqindex_g"],
                                                sample["onehot_g"], sample["seqpos_g"])
        for value in features[identifier].values():
            if value.ndim != 2 or value.shape[0] != len(row["node_seqindex_g"]) or not torch.isfinite(value).all():
                raise ValueError("Feature rows do not align with finite selected residues")
    return alignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT/"data/processed/mpnn_confirmation.pt")
    parser.add_argument("--backbones", type=Path, default=ROOT/"data/processed/protein_backbone_confirmation.pt")
    parser.add_argument("--output", type=Path, default=ROOT/"data/processed/mpnn_confirmation_aligned.pt")
    args = parser.parse_args()
    manifest = args.output.with_suffix(".alignment.json")
    if args.output.exists() or manifest.exists():
        raise FileExistsError("Refusing to replace an aligned feature cache")
    features = torch.load(args.features, map_location="cpu", weights_only=False)
    backbones = torch.load(args.backbones, map_location="cpu", weights_only=False)
    surface_path = ROOT/"data/processed/sabdab_temporal_surface.pt"
    split_path = ROOT/"results/sabdab_temporal_split.json"
    ids = json.loads(split_path.read_text())["split"]["test"]
    surface = {sample["id"]: sample for sample in torch.load(surface_path, map_location="cpu", weights_only=False)["samples"]
               if sample["id"] in set(ids)}
    if set(features["features"]) != set(ids):
        raise ValueError("Feature cache does not exactly cover the frozen102 confirmation cohort")
    alignment = bind(features["features"], backbones["samples"], surface)
    provenance = dict(features["provenance"], alignment=alignment,
                      alignment_binding=dict(parent_feature_cache_sha256=digest(args.features),
                                             backbone_cache_sha256=digest(args.backbones),
                                             external_cache_sha256=digest(surface_path), external_split_sha256=digest(split_path),
                                             script_sha256=digest(__file__), includes_labels=False,
                                             task_predictions=False, count=len(alignment)))
    torch.save(dict(features=features["features"], provenance=provenance), args.output)
    manifest.write_text(json.dumps(dict(aligned_cache_sha256=digest(args.output), provenance=provenance), indent=2), encoding="utf8")
    print("Bound exact sequence and row-order hashes for", len(alignment), "label-free feature records", flush=True)


if __name__ == "__main__":
    main()
