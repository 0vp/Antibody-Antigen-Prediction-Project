"""Label-free full isolated antigen backbones for innerTRAIN/VAL and DEV only."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser

from .asep_surface_data import observed_to_seqres
from .data import residues
from .external_development import development_samples
from .inner_split import digest, load_group_split
from .mpnn_features import backbone_array
from .sabdab_temporal_surface import inputs as temporal_inputs, load_pair

ROOT = Path(__file__).resolve().parents[2]


def record(sequence, backbone, selected, node_ca):
    selected = torch.as_tensor(selected, dtype=torch.long)
    if len(backbone) != len(sequence) or len(selected) != len(node_ca):
        raise ValueError("Unaligned full-sequence backbone")
    if not torch.isfinite(backbone[selected, 1]).all():
        raise ValueError("Existing selected nodes must have observed CA")
    residual = backbone[selected, 1].double()-node_ca.double()
    error = float((residual-residual.mean(0)).abs().max())
    if error > 2e-4:
        raise ValueError("Backbone ordering differs from selected node cache")
    return dict(sequence_g=sequence, backbone_g=backbone, node_seqindex_g=selected, ca_alignment_error=error)


def main():
    torch.set_num_threads(1)
    output = ROOT/"data/processed/protein_backbone_inner_development.pt"
    manifest = ROOT/"results/protein_backbone_inner_development_manifest.json"
    if output.exists() or manifest.exists():
        raise FileExistsError("Refusing to replace label-free backbones")
    cache = ROOT/"data/processed/asep_surface.pt"
    split_path = ROOT/"results/asep_inner_antigen_split.json"
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(split_path, bundle)
    identifiers = set(split["train"]+split["val"])
    bases = {sample["id"]: sample for sample in bundle["samples"] if sample["id"] in identifiers}
    del bundle
    records = {}
    graph_root = ROOT/"data/raw/asep_curated/asepv1.2.0/asepv1_interim_graphs"
    archive = ROOT/"data/raw/asep_archive/asepv1.2.0/structures.tar.gz"
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            identifier = Path(member.name).stem
            if not member.isfile() or identifier not in bases:
                continue
            raw = torch.load(graph_root/f"{identifier}.pt", weights_only=False, map_location="cpu")
            (chain, sequence), = raw["seqres"]["ag"].items()
            with tar.extractfile(member) as stream:
                structure = PDBParser(QUIET=True).get_structure(identifier, io.StringIO(stream.read().decode("utf8")))[0]
            observed = residues(structure[chain])
            mask = np.asarray(raw["mapping"]["ag"]["seqres2surf"]).astype(bool)
            positions = observed_to_seqres(sequence, observed, mask)
            backbone = backbone_array(observed, positions, len(sequence))
            records[identifier] = record(sequence, backbone, np.flatnonzero(mask), bases[identifier]["node_pos_g"])
            if len(records) % 200 == 0:
                print("label-free full antigen backbones", len(records), flush=True)
    if set(records) != identifiers:
        raise ValueError("Incomplete inner backbone cohort")
    del bases
    external_cache = ROOT/"data/processed/sabdab_temporal_surface.pt"
    external_split = ROOT/"results/sabdab_temporal_split.json"
    samples = development_samples(torch.load(external_cache, weights_only=False), json.loads(external_split.read_text()))
    paths, inputs = temporal_inputs(ROOT)
    for sample in samples:
        identifier = sample["id"]
        job = inputs["sequence_jobs"][identifier]
        path = ROOT/"data/raw/sabdab_temporal/structures"/f"{identifier}.cif"
        partners = load_pair(path, inputs["candidates"][identifier], inputs["mapping_audit"][identifier], job)
        observed, positions = partners["ag"]
        records[identifier] = record(job["antigen_sequence"], backbone_array(observed, positions, len(job["antigen_sequence"])),
                                     sample["seqpos_g"], sample["node_pos_g"])
    provenance = dict(protocol="Full isolated antigen sequence/backbone, no labels, no antibody coordinates, no confirmation",
                      inner_cache_sha256=digest(cache), inner_split_sha256=digest(split_path),
                      external_cache_sha256=digest(external_cache), external_split_sha256=digest(external_split),
                      structure_archive_sha256=digest(archive), count=len(records),
                      external_confirmation_processed=False,
                      sources={str(path): digest(path) for path in [Path(__file__), ROOT/"src/gnn_extensions/mpnn_features.py",
                               ROOT/"src/gnn_extensions/asep_surface_data.py", ROOT/"src/gnn_extensions/sabdab_temporal_surface.py", *paths.values()]})
    torch.save(dict(samples=records, provenance=provenance), output)
    provenance["cache_sha256"] = digest(output)
    manifest.write_text(json.dumps(provenance, indent=2), encoding="utf8")
    print("Saved", len(records), "label-free isolated backbones", flush=True)


if __name__ == "__main__":
    main()
