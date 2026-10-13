"""Compare optional PyG encoder with official weights on TRAIN structures only.

No epitope model is constructed or evaluated. This preserves existing feature
caches and reports per-layer node/edge errors plus cached embedding agreement.
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser

from .asep_surface_data import observed_to_seqres
from .data import residues
from .inner_split import digest
from .mpnn_features import backbone_array, load_encoders
from .mpnn_pyg_encoder import PyGBackboneEncoder

ROOT = Path(__file__).resolve().parents[2]


def errors(expected, actual, atol=1e-5, rtol=1e-5):
    torch.testing.assert_close(expected, actual, atol=atol, rtol=rtol)
    delta = (expected-actual).abs()
    return dict(maximum_absolute=float(delta.max()), mean_absolute=float(delta.mean()))


@torch.no_grad()
def compare_packed(module, reference, pyg, coordinates, mask, position, chain):
    edges, index = reference.features(coordinates, mask, position, chain)
    nodes = torch.zeros(edges.shape[:2]+(edges.shape[-1],), dtype=edges.dtype)
    edges = reference.W_e(edges)
    attend = module.gather_nodes(mask[..., None], index).squeeze(-1)*mask[..., None]
    _, _, actual_index, states = pyg.encode_packed(coordinates, mask, position, chain, return_states=True)
    assert torch.equal(index, actual_index)
    layers = []
    for number, (layer, (actual_nodes, actual_edges)) in enumerate(zip(reference.encoder_layers, states), 1):
        nodes, edges = layer(nodes, edges, index, mask, attend)
        layers.append(dict(layer=number, node=errors(nodes, actual_nodes), edge=errors(edges, actual_edges)))
        assert actual_nodes[mask.eq(0)].eq(0).all()
    return nodes, states[-1][0], layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT/"results/mpnn_pyg_encoder_parity.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace a parity record")
    if args.count < 1:
        raise ValueError("Positive TRAIN example count required")
    torch.set_num_threads(1)
    repository = ROOT/"tmp/reference-proteinmpnn"
    weights = repository/"vanilla_model_weights/v_48_020.pt"
    module, encoders = load_encoders(repository, weights)
    pyg_encoders = {name: PyGBackboneEncoder(model) for name, model in encoders.items()}
    split_path = ROOT/"results/asep_inner_antigen_split.json"
    inner = json.loads(split_path.read_text())["split"]
    selected = sorted(inner["train"])[:args.count]
    if len(selected) != args.count:
        raise ValueError("Too many requested TRAIN examples")
    cache_path = ROOT/"data/processed/mpnn_inner_development.pt"
    manifest_path = ROOT/"results/mpnn_inner_development_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert digest(cache_path) == manifest["feature_cache_sha256"]
    cache = torch.load(cache_path, weights_only=False, map_location="cpu")["features"]
    archive = ROOT/"data/raw/asep_archive/asepv1.2.0/structures.tar.gz"
    graph_root = ROOT/"data/raw/asep_curated/asepv1.2.0/asepv1_interim_graphs"
    real, raw_hashes = [], {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            identifier = Path(member.name).stem
            if not member.isfile() or identifier not in selected:
                continue
            raw_path = graph_root/f"{identifier}.pt"
            raw = torch.load(raw_path, weights_only=False, map_location="cpu")
            (chain, sequence), = raw["seqres"]["ag"].items()
            with tar.extractfile(member) as stream:
                text = stream.read().decode("utf8")
            structure = PDBParser(QUIET=True).get_structure(identifier, io.StringIO(text))[0]
            observed = residues(structure[chain])
            surface = np.asarray(raw["mapping"]["ag"]["seqres2surf"]).astype(bool)
            positions = observed_to_seqres(sequence, observed, surface)
            backbone = backbone_array(observed, positions, len(sequence))
            present = torch.isfinite(backbone).all(-1).all(-1)
            coordinates = torch.nan_to_num(backbone-backbone[present, 1].mean(0), nan=0.)[None]
            mask, position = present.float()[None], torch.arange(len(sequence))[None]
            row = dict(id=identifier, full_sequence_length=len(sequence), selected_nodes=int(surface.sum()), encoders={})
            for name, encoder in encoders.items():
                original, ported, layers = compare_packed(module, encoder, pyg_encoders[name], coordinates,
                                                        mask, position, torch.ones_like(position))
                selected_features = torch.cat((ported[0], present.float()[:, None]), -1)[surface]
                row["encoders"][name] = dict(layers=layers,
                    final_full_node=errors(original, ported), cached_selected=errors(cache[identifier][name], selected_features))
            real.append(row)
            raw_hashes[identifier] = digest(raw_path)
            if len(real) == len(selected):
                break
    assert {row["id"] for row in real} == set(selected)
    synthetic = []
    for batch in (1, 2):
        generator = torch.Generator().manual_seed(114)
        coordinates = torch.randn(batch, 61, 4, 3, generator=generator).cumsum(1)
        mask = torch.ones(batch, 61)
        mask[:, [8, 25, 60]] = 0
        position = torch.arange(61)[None].expand(batch, -1)
        _, _, layers = compare_packed(module, encoders["pretrained"], pyg_encoders["pretrained"],
                                     coordinates, mask, position, torch.ones_like(position))
        synthetic.append(dict(batch=batch, seed=114, nodes_per_graph=61, missing_positions=[8, 25, 60], layers=layers))
    sources = [Path(__file__), ROOT/"src/gnn_extensions/mpnn_pyg_encoder.py", ROOT/"src/gnn_extensions/mpnn_features.py",
               ROOT/"tests/test_mpnn_pyg_encoder.py", repository/"protein_mpnn_utils.py", weights,
               ROOT/"src/gnn_extensions/asep_surface_data.py", ROOT/"src/gnn_extensions/data.py"]
    result = dict(protocol="Optional PyG port parity only, no task models or labels or confirmation evaluation",
                  threads=1, dtype="float32", tolerance=dict(atol=1e-5, rtol=1e-5),
                  source_commit="8907e6671bfbfc92303b5f79c4b5e6ce47cdef57",
                  aggregation="PyG message/edge passing with official ordered fixed-k sum; generic scatter_add was rejected after ~3e-5 synthetic edge drift",
                  training_selection="First5 lexicographically sorted INNER TRAIN IDs, independent of labels/performance",
                  train_ids=selected, synthetic=synthetic, real_training=sorted(real, key=lambda row: row["id"]),
                  feature_cache_sha256=digest(cache_path), feature_manifest_sha256=digest(manifest_path),
                  split_sha256=digest(split_path), structures_archive_sha256=digest(archive),
                  raw_graph_sha256=raw_hashes, source_sha256={str(path.relative_to(ROOT)): digest(path) for path in sources},
                  existing_extraction_or_training_modified=False,
                  gradient_check="Float64 node, edge and all parameter gradients passed atol=rtol=1e-10 in tests/test_mpnn_pyg_encoder.py")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
