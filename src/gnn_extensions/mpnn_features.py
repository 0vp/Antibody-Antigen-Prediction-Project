"""Frozen ProteinMPNN antigen-structure embeddings, without partner contacts.

Encode the FULL antigen backbone before selecting the existing surface nodes.
Both pretrained and fixed-random encoders receive the same isolated structure.
Missing N/CA/C/O positions are masked, never a reason to remove an example.
This extraction CLI only processes inner TRAIN/validation and external DEV.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser

from .asep_surface_data import observed_to_seqres
from .data import residues
from .inner_split import digest, load_group_split

ROOT = Path(__file__).resolve().parents[2]


def load_encoders(repository, weights):
    spec = importlib.util.spec_from_file_location("proteinmpnn_reference", repository/"protein_mpnn_utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checkpoint = torch.load(weights, weights_only=False, map_location="cpu")
    kwargs = dict(num_letters=21, node_features=128, edge_features=128, hidden_dim=128,
                  num_encoder_layers=3, num_decoder_layers=3, k_neighbors=checkpoint["num_edges"],
                  augment_eps=0., dropout=0.)
    torch.manual_seed(20261013)
    random = module.ProteinMPNN(**kwargs).eval().requires_grad_(False)
    pretrained = module.ProteinMPNN(**kwargs)
    pretrained.load_state_dict(checkpoint["model_state_dict"])
    pretrained.eval().requires_grad_(False)
    return module, dict(pretrained=pretrained, random=random)


@torch.no_grad()
def encode_backbone(module, model, backbone):
    if backbone.ndim != 3 or backbone.shape[1:] != (4, 3):
        raise ValueError("Full antigen N/CA/C/O array required")
    present = torch.isfinite(backbone).all(-1).all(-1)
    if not present.any():
        raise ValueError("Antigen has no complete observed backbone")
    # Translation before zero filling makes missing positions independent of pose.
    origin = backbone[present, 1].mean(0)
    x = torch.nan_to_num(backbone-origin, nan=0.)[None]
    mask = present.float()[None]
    position = torch.arange(len(backbone))[None]
    chain = torch.ones_like(position)
    edges, index = model.features(x, mask, position, chain)
    nodes = torch.zeros(edges.shape[:2]+(edges.shape[-1],))
    edges = model.W_e(edges)
    attend = module.gather_nodes(mask[..., None], index).squeeze(-1)*mask[..., None]
    for layer in model.encoder_layers:
        nodes, edges = layer(nodes, edges, index, mask, attend)
    output = torch.cat([nodes[0], present.float()[:, None]], -1)
    if not torch.isfinite(output).all():
        raise ValueError("Nonfinite frozen structural features")
    return output


def backbone_array(observed, positions, length):
    result = torch.full((length, 4, 3), float("nan"))
    if len(observed) != len(positions) or len(set(map(int, positions))) != len(positions):
        raise ValueError("Unique aligned full-sequence backbone positions required")
    for residue, position in zip(observed, positions):
        for atom_index, atom_name in enumerate(("N", "CA", "C", "O")):
            if atom_name in residue:
                result[int(position), atom_index] = torch.tensor(residue[atom_name].coord.copy())
    return result


def extract_pair(module, encoders, backbone, selected, expected_ca):
    selected = torch.as_tensor(selected, dtype=torch.long)
    if len(selected) != len(expected_ca) or not torch.isfinite(backbone[selected, 1]).all():
        raise ValueError("Selected nodes must retain aligned observed CA")
    residual = backbone[selected, 1].double()-expected_ca.double()
    ca_error = float((residual-residual.mean(0)).abs().max())
    # Existing independently centered coordinates were saved as float32;
    # subtracting large crystallographic origins can round by several 1e-5A.
    if ca_error > 2e-4:
        raise ValueError(f"Full backbone and existing node ordering disagree: {ca_error}")
    features = {name: encode_backbone(module, model, backbone)[selected] for name, model in encoders.items()}
    return features, dict(full_sequence_length=len(backbone), selected_nodes=len(selected), ca_translation_error=ca_error,
                          complete_selected_backbone=int(features["pretrained"][:, -1].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=ROOT/"tmp/reference-proteinmpnn")
    parser.add_argument("--weights", type=Path, default=ROOT/"tmp/reference-proteinmpnn/vanilla_model_weights/v_48_020.pt")
    parser.add_argument("--output", type=Path, default=ROOT/"data/processed/mpnn_inner_development.pt")
    parser.add_argument("--manifest", type=Path, default=ROOT/"results/mpnn_inner_development_manifest.json")
    args = parser.parse_args()
    if args.output.exists() or args.manifest.exists():
        raise FileExistsError("Refusing to replace structural features")
    torch.set_num_threads(1)
    module, encoders = load_encoders(args.repository, args.weights)
    cache = ROOT/"data/processed/asep_surface.pt"
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split_path = ROOT/"results/asep_inner_antigen_split.json"
    split = load_group_split(split_path, bundle)
    selected_ids = set(split["train"]+split["val"])
    bases = {s["id"]: s for s in bundle["samples"] if s["id"] in selected_ids}
    del bundle
    graph_root = ROOT/"data/raw/asep_curated/asepv1.2.0/asepv1_interim_graphs"
    archive = ROOT/"data/raw/asep_archive/asepv1.2.0/structures.tar.gz"
    features, diagnostics = {}, []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            identifier = Path(member.name).stem
            if not member.isfile() or identifier not in bases:
                continue
            raw = torch.load(graph_root/f"{identifier}.pt", weights_only=False, map_location="cpu")
            (chain, sequence), = raw["seqres"]["ag"].items()
            with tar.extractfile(member) as stream:
                text = stream.read().decode("utf8")
            structure = PDBParser(QUIET=True).get_structure(identifier, io.StringIO(text))[0]
            observed = residues(structure[chain])
            mask = np.asarray(raw["mapping"]["ag"]["seqres2surf"]).astype(bool)
            positions = observed_to_seqres(sequence, observed, mask)
            backbone = backbone_array(observed, positions, len(sequence))
            features[identifier], row = extract_pair(module, encoders, backbone, np.flatnonzero(mask), bases[identifier]["node_pos_g"])
            diagnostics.append(dict(id=identifier, cohort="inner", structure_sha256=hashlib.sha256(text.encode()).hexdigest(), **row))
            if len(features) % 50 == 0:
                print("isolated antigen structural features", len(features), flush=True)
    if set(features) != selected_ids:
        raise ValueError("Incomplete inner feature cohort")
    del bases
    from .external_development import development_samples
    from .sabdab_temporal_surface import inputs as temporal_inputs, load_pair
    external_cache = ROOT/"data/processed/sabdab_temporal_surface.pt"
    external_split = ROOT/"results/sabdab_temporal_split.json"
    development = development_samples(torch.load(external_cache, weights_only=False), json.loads(external_split.read_text()))
    _, records = temporal_inputs(ROOT)
    for sample in development:
        identifier = sample["id"]
        path = ROOT/"data/raw/sabdab_temporal/structures"/f"{identifier}.cif"
        job = records["sequence_jobs"][identifier]
        partners = load_pair(path, records["candidates"][identifier], records["mapping_audit"][identifier], job)
        observed, positions = partners["ag"]
        backbone = backbone_array(observed, positions, len(job["antigen_sequence"]))
        features[identifier], row = extract_pair(module, encoders, backbone, sample["seqpos_g"], sample["node_pos_g"])
        diagnostics.append(dict(id=identifier, cohort="external_development", structure_sha256=digest(path), **row))
    sources = [Path(__file__), args.repository/"protein_mpnn_utils.py", args.weights,
               ROOT/"src/gnn_extensions/asep_surface_data.py", ROOT/"src/gnn_extensions/sabdab_temporal_surface.py"]
    result = dict(protocol="Frozen isolated-antigen full-backbone graph features; no sequence decoder, no epitope supervision, no other partner",
                  inner_cache_sha256=digest(cache), inner_split_sha256=digest(split_path),
                  external_cache_sha256=digest(external_cache), external_split_sha256=digest(external_split),
                  sources={str(path): digest(path) for path in sources}, feature_dimension=129,
                  random_encoder_seed=20261013, missing_backbone="zero encoder vector plus explicit presence flag0; cohort retained",
                  pretrained_source="https://github.com/dauparas/ProteinMPNN", confirmation_processed=False, rows=diagnostics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(features=features, provenance=result), args.output)
    result["feature_cache_sha256"] = digest(args.output)
    args.manifest.write_text(json.dumps(result, indent=2), encoding="utf8")
    print("Saved", len(features), "inner/development features", flush=True)


if __name__ == "__main__":
    main()
