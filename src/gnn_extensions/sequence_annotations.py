"""Label-blind full-sequence positions for the existing curated residue nodes.

Coordinates/labels are not inputs to this metadata transformation. Antigen
positions index the full SEQRES chain, not the filtered surface-node ordinal.
Antibody positions are local to H or L, with chain membership kept separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def annotate(raw):
    antigens = list(raw["seqres"]["ag"].items())
    if len(antigens) != 1:
        raise ValueError("Expected a single curated antigen SEQRES chain")
    chain_name, antigen = antigens[0]
    mask_g = np.asarray(raw["mapping"]["ag"]["seqres2surf"]).astype(bool)
    mask_b = np.asarray(raw["mapping"]["ab"]["seqres2cdr"]).astype(bool)
    heavy, light = raw["seqres"]["ab"]["H"], raw["seqres"]["ab"]["L"]
    if len(mask_g) != len(antigen) or len(mask_b) != len(heavy)+len(light):
        raise ValueError("SEQRES lengths and curated node masks disagree")
    g = np.flatnonzero(mask_g)
    b = np.flatnonzero(mask_b)
    chain_b = (b >= len(heavy)).astype(np.int64)
    local_b = b-chain_b*len(heavy)
    return dict(seqpos_g=g.tolist(), chain_g=np.zeros(len(g), dtype=np.int64).tolist(),
                seqpos_b=local_b.tolist(), chain_b=chain_b.tolist(), full_seqindex_b=b.tolist(),
                antigen_chain_name=chain_name, antibody_chain_names=["H", "L"],
                antigen_seqres_length=len(antigen), antibody_seqres_lengths=[len(heavy), len(light)],
                antigen_sequence_sha256=hashlib.sha256(antigen.encode("utf8")).hexdigest())


def sequence_relations(positions, chains, edge_index):
    """0=spatial/other; 1=within-chain sequence gap1; 2=within-chain gap2."""
    source, target = edge_index
    gap = (positions[source]-positions[target]).abs()
    same_chain = chains[source] == chains[target]
    relation = torch.zeros(len(source), dtype=torch.long, device=edge_index.device)
    relation[same_chain & (gap == 1)] = 1
    relation[same_chain & (gap == 2)] = 2
    return relation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT/"data/raw/asep_curated/asepv1.2.0/asepv1_interim_graphs")
    parser.add_argument("--manifest", type=Path, default=ROOT/"results/asep_surface_data_manifest.json")
    parser.add_argument("--groups", type=Path, default=ROOT/"results/asep_sequence_groups.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/asep_sequence_positions.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite existing sequence annotations")
    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    groups = json.loads(args.groups.read_text(encoding="utf8"))["groups"]
    diagnostics = {row["id"]: row for row in manifest["complexes"]}
    samples, file_hashes = {}, {}
    for identifier in [item for ids in manifest["split"].values() for item in ids]:
        path = args.raw/f"{identifier}.pt"
        raw = torch.load(path, weights_only=False, map_location="cpu")
        annotation = annotate(raw)
        if (len(annotation["seqpos_g"]) != diagnostics[identifier]["antigen_nodes"]
                or len(annotation["seqpos_b"]) != diagnostics[identifier]["antibody_nodes"]):
            raise ValueError(f"Annotation count differs from curated node count: {identifier}")
        if annotation["antigen_sequence_sha256"] != groups[identifier]:
            raise ValueError(f"Antigen SEQRES differs from existing grouping: {identifier}")
        samples[identifier] = annotation
        file_hashes[identifier] = digest(path)
    result = dict(protocol="Label-blind node sequence/chain metadata for all mapping-valid curated structures; no labels or model predictions used",
                  definitions=dict(seqpos_g="0-based index into full antigen SEQRES; order matches x_g and edge_index_g",
                                   chain_g="All0 for the single curated antigen chain",
                                   seqpos_b="0-based index within the residue's own heavy/light SEQRES chain; order matches x_b",
                                   chain_b="0=heavy H;1=light L; always check chain identity before using sequence gap",
                                   full_seqindex_b="0-based index into concatenated H+L SEQRES, before CDR filtering",
                                   relation="sequence_relations maps same-chain absolute sequence gaps1/2 to classes1/2; all other edges to0",
                                   warning="Filtered graph node ordinal is not a full-sequence index. These annotations do not add, prune or relabel contact edges."),
                  provenance=dict(surface_manifest_sha256=digest(args.manifest),
                                  surface_cache_sha256=manifest["cache_sha256"],
                                  sequence_groups_sha256=digest(args.groups),
                                  source=manifest["source"],
                                  script_sha256=digest(__file__), raw_graph_sha256=file_hashes),
                  count=len(samples), samples=samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print("Saved", len(samples), "label-blind node sequence annotations to", args.output, flush=True)


if __name__ == "__main__":
    main()
