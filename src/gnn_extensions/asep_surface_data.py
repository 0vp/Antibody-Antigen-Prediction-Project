"""Approximate independent-partner surfaces for the curated AsEP graph split.

This is a portable surface component experiment, not dMaSIF or a faithful SDF
surface reproduction. All own-partner atoms determine visibility. Only visible
candidates owned by curated antigen-surface / antibody-CDR nodes are retained.
Labels and cross-partner geometry never determine sampling, features or edges.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree

from .asep_data import sha256
from .data import AA, atoms_for, fps, residues


def observed_to_seqres(full_sequence: str, observed: list, required=None) -> np.ndarray:
    """Map observed canonical residues to their exact matching SEQRES positions."""
    sequence = "".join(seq1(residue.resname) for residue in observed)
    if sequence == full_sequence:
        return np.arange(len(observed))
    aligner = PairwiseAligner(mode="global", match_score=2, mismatch_score=-8,
                             open_gap_score=-6, extend_gap_score=-.5)
    # Repeated residues can give equivalent gap placements. Prefer an optimal
    # exact alignment compatible with the existing structural node mask.
    minimum_missing = len(full_sequence)
    for alignment in itertools.islice(aligner.align(full_sequence, sequence), 512):
        mapping = np.full(len(observed), -1, dtype=np.int64)
        exact = True
        for (full_start, full_end), (observed_start, observed_end) in zip(*alignment.aligned):
            if full_sequence[full_start:full_end] != sequence[observed_start:observed_end]:
                exact = False
                break
            mapping[observed_start:observed_end] = np.arange(full_start, full_end)
        if not exact or (mapping < 0).any():
            continue
        missing = [] if required is None else np.setdiff1d(np.flatnonzero(required), mapping)
        minimum_missing = min(minimum_missing, len(missing))
        if not len(missing):
            return mapping
    raise ValueError(f"No exact optimal alignment covers all curated nodes (minimum missing {minimum_missing}; checked at most 512 optimal alignments)")


def align_partner(structure, raw: dict, partner: str, expected_nodes: int):
    sequences = raw["seqres"][partner]
    chains = ["H", "L"] if partner == "ab" else list(sequences)
    if partner == "ag" and len(chains) != 1:
        raise ValueError("Expected a single curated antigen chain")
    mask_name = "seqres2cdr" if partner == "ab" else "seqres2surf"
    mask = np.asarray(raw["mapping"][partner][mask_name]).astype(bool)
    if int(mask.sum()) != expected_nodes:
        raise ValueError("Curated node count differs from sequence mapping mask")
    full_to_node = np.full(len(mask), -1, dtype=np.int64)
    full_to_node[mask] = np.arange(expected_nodes)
    all_residues, owner_nodes = [], []
    node_ca = np.full((expected_nodes, 3), np.nan)
    offset = 0
    for chain in chains:
        if chain not in structure:
            raise ValueError(f"Curated structure lacks chain {chain!r}")
        observed = residues(structure[chain])
        required = mask[offset:offset + len(sequences[chain])]
        seqres_positions = observed_to_seqres(sequences[chain], observed, required) + offset
        graph_nodes = full_to_node[seqres_positions]
        for residue, node in zip(observed, graph_nodes):
            if node >= 0:
                if np.isfinite(node_ca[node]).all():
                    raise ValueError("Two observed residues map to the same curated node")
                node_ca[node] = residue["CA"].coord
        all_residues.extend(observed)
        owner_nodes.extend(graph_nodes.tolist())
        offset += len(sequences[chain])
    if offset != len(mask) or not np.isfinite(node_ca).all():
        missing = np.flatnonzero(~np.isfinite(node_ca).all(axis=1)).tolist()
        raise ValueError(f"Selected curated nodes lack observed CA coordinates: {missing}")
    return all_residues, np.asarray(owner_nodes), node_ca


def sample_partner(all_residues, owner_nodes, node_ca, count, patches, seed):
    """Equal 3.1A atom spheres, 18 directions, full-partner visibility then FPS."""
    rng = np.random.default_rng(seed)
    atoms, atom_residues = atoms_for(all_residues)
    direction = rng.normal(size=(len(atoms), 18, 3))
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    candidates = (atoms[:, None] + 3.1 * direction).reshape(-1, 3)
    normals = direction.reshape(-1, 3)
    source_atoms = np.repeat(np.arange(len(atoms)), 18)
    candidate_nodes = owner_nodes[atom_residues[source_atoms]]
    # Buried/non-CDR atoms still occlude; masking them out first creates cut faces.
    visible = cKDTree(atoms).query(candidates)[0] >= 3.1 - 1e-5
    keep = visible & (candidate_nodes >= 0)
    candidates, normals = candidates[keep], normals[keep]
    source_atoms, candidate_nodes = source_atoms[keep], candidate_nodes[keep]
    if len(candidates) < 2:
        raise ValueError("Too few exposed candidates owned by curated nodes")
    if len(candidates) > 4000:
        subset = rng.choice(len(candidates), 4000, replace=False)
        candidates, normals = candidates[subset], normals[subset]
        source_atoms, candidate_nodes = source_atoms[subset], candidate_nodes[subset]
    chosen = fps(torch.tensor(candidates, dtype=torch.float32), count).numpy()
    positions, normals, owners = candidates[chosen], normals[chosen], candidate_nodes[chosen]
    point_residues = atom_residues[source_atoms[chosen]]
    chemistry = np.eye(21)[[AA.index(seq1(all_residues[i].resname)) for i in point_residues]]
    distances = cKDTree(positions).query(positions, k=min(9, len(positions)))[0][:, 1:]
    geometry = np.stack([distances.mean(1), distances.std(1), distances.min(1), distances.max(1)], axis=1) / 10
    origin = positions.mean(0)
    pos = torch.tensor(positions - origin, dtype=torch.float32)
    surface = {"pos": pos, "normal": torch.tensor(normals, dtype=torch.float32),
               "x_native25": torch.tensor(np.concatenate([chemistry, geometry], axis=1), dtype=torch.float32),
               "owner": torch.tensor(owners, dtype=torch.long), "patch_index": fps(pos, patches)}
    node_pos = torch.tensor(node_ca - origin, dtype=torch.float32)
    centers = pos[surface["patch_index"]]
    surface["patch_neighbors"] = torch.cdist(centers, pos).topk(min(12, len(pos)), largest=False).indices
    distances, indices = torch.cdist(node_pos, centers).topk(min(3, len(centers)), largest=False)
    weights = distances.clamp_min(1e-6).pow(-2)
    surface["node_patch_index"] = indices
    surface["node_patch_weights"] = weights / weights.sum(-1, keepdim=True)
    if not all(torch.isfinite(value).all() for value in surface.values()):
        raise ValueError("Nonfinite surface tensor")
    return surface, node_pos


def convert_structure(text: str, identifier: str, base: dict, raw: dict,
                      antigen_points=128, antibody_points=64, antigen_patches=16, antibody_patches=8):
    structure = PDBParser(QUIET=True).get_structure(identifier, io.StringIO(text))[0]
    surfaces, node_positions = {}, {}
    for partner, points, patches, key in (("ag", antigen_points, antigen_patches, "g"),
                                         ("ab", antibody_points, antibody_patches, "b")):
        observed, owner, node_ca = align_partner(structure, raw, partner, len(base[f"x_{key}"]))
        seed = int.from_bytes(hashlib.sha256(f"{identifier}/{partner}".encode()).digest()[:8], "little")
        surfaces[partner], node_positions[partner] = sample_partner(observed, owner, node_ca, points, patches, seed)
        graph_onehot = base[f"onehot_{key}"][surfaces[partner]["owner"]]
        if not torch.equal(graph_onehot, surfaces[partner]["x_native25"][:, :20]):
            raise ValueError("Surface-owner amino acid disagrees with the curated feature mapping")
    labels = dict(base["labels"])
    labels["surface_y_g"] = labels["y_g"][surfaces["ag"]["owner"]]
    labels["coarse_y_g"] = labels["surface_y_g"][surfaces["ag"]["patch_neighbors"]].mean(-1)
    return {**base, "ag_surface": surfaces["ag"], "ab_surface": surfaces["ab"],
            "node_pos_g": node_positions["ag"], "node_pos_b": node_positions["ab"], "labels": labels}


def prepare(root: Path, antigen_points=128, antibody_points=64, antigen_patches=16, antibody_patches=8):
    root = root.resolve()
    output = root / "data/processed/asep_surface.pt"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing surface cache: {output}")
    archive = root / "data/raw/asep_archive/asepv1.2.0/structures.tar.gz"
    graph_root = root / "data/raw/asep_curated/asepv1.2.0/asepv1_interim_graphs"
    base_path = root / "data/processed/asep.pt"
    bundle = torch.load(base_path, map_location="cpu", weights_only=False)
    bases = {sample["id"]: sample for sample in bundle["samples"]}
    converted, diagnostics, excluded = {}, [], []
    split_lookup = {identifier: name for name, ids in bundle["split"].items() for identifier in ids}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".pdb"):
                continue
            identifier = Path(member.name).stem
            if identifier not in bases:
                raise ValueError(f"Structure ID absent from curated dataset: {identifier}")
            if identifier in converted:
                raise ValueError(f"Duplicate structure ID: {identifier}")
            raw = torch.load(graph_root / f"{identifier}.pt", map_location="cpu", weights_only=False)
            with tar.extractfile(member) as stream:
                text = stream.read().decode("utf8")
            try:
                sample = convert_structure(text, identifier, bases[identifier], raw,
                                           antigen_points, antibody_points, antigen_patches, antibody_patches)
            except Exception as error:
                excluded.append({"id": identifier, "split": split_lookup[identifier], "reason": str(error)})
                print("excluded structure mapping", identifier, str(error), flush=True)
                continue
            converted[identifier] = sample
            diagnostics.append({"id": identifier, "structure_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                "antigen_nodes": len(sample["x_g"]), "antibody_nodes": len(sample["x_b"]),
                                "antigen_surface_points": len(sample["ag_surface"]["pos"]),
                                "antibody_surface_points": len(sample["ab_surface"]["pos"]),
                                "sampled_antigen_node_coverage": float(sample["ag_surface"]["owner"].unique().numel() / len(sample["x_g"])),
                                "sampled_antibody_node_coverage": float(sample["ab_surface"]["owner"].unique().numel() / len(sample["x_b"]))})
            if len(converted) % 100 == 0:
                print("prepared curated surface pairs", len(converted), flush=True)
    covered = set(converted) | {row["id"] for row in excluded}
    if covered != set(bases):
        raise ValueError(f"Missing curated structure IDs: {sorted(set(bases) - covered)}")
    if len(converted) < 1000:
        raise ValueError(f"Insufficient mapping-valid curated structures: {len(converted)}")
    params = {"antigen_points": antigen_points, "antibody_points": antibody_points,
              "antigen_patches": antigen_patches, "antibody_patches": antibody_patches,
              "sphere_radius_A": 3.1, "directions_per_atom": 18, "candidate_cap": 4000}
    source = {"base_cache_sha256": sha256(base_path), "structure_archive_sha256": sha256(archive),
              "base_source": bundle["source"], "processor_sha256": sha256(Path(__file__))}
    ordered = [converted[sample["id"]] for sample in bundle["samples"] if sample["id"] in converted]
    split = {name: [identifier for identifier in ids if identifier in converted] for name, ids in bundle["split"].items()}
    new_index = {sample["id"]: i for i, sample in enumerate(ordered)}
    split_indices = {name: torch.tensor([new_index[identifier] for identifier in ids]) for name, ids in split.items()}
    result = {**bundle, "samples": ordered, "split": split, "split_indices": split_indices,
              "surface_source": source, "surface_parameters": params}
    torch.save(result, output)
    manifest = {"protocol": "Approximate independently centered surfaces on a structure-mapping-valid subset of the official AsEP epitope-group split; not SDF/dMaSIF",
                "source": source, "cache_sha256": sha256(output), "parameters": params,
                "schema": {"ag_surface/ab_surface": {"pos": "float32[P,3] independently centered partner frame",
                                                     "normal": "float32[P,3]", "x_native25": "float32[P,25] amino acid onehot21 + neighbor-distance statistics4",
                                                     "owner": "int64[P] index into existing x_g/x_b curated nodes",
                                                     "patch_index": "int64[K] label-blind farthest-point samples",
                                                     "patch_neighbors": "int64[K,min(12,P)] nearest surface points",
                                                     "node_patch_index": "int64[N,min(3,K)] nearest patches",
                                                     "node_patch_weights": "float32[N,min(3,K)] normalized inverse squared distance weights"},
                           "node_pos_g/node_pos_b": "float32[N,3] every existing curated node CA, in its matching surface frame",
                           "labels.surface_y_g": "float32[Pg] existing y_g indexed by ag_surface.owner; supervision only",
                           "labels.coarse_y_g": "float32[Kg] mean labels over nearest 12 surface points; supervision only"},
                "sampling_policy": "All canonical own-partner heavy atoms occlude surface candidates; candidates retained only for mapped curated nodes. No labels, contacts or cross-partner distances used for inputs.",
                "split": split, "excluded": excluded,
                "counts": {name: {"original": len(bundle["split"][name]), "retained": len(ids), "excluded": len(bundle["split"][name]) - len(ids)} for name, ids in split.items()},
                "selection_policy": "Complexes excluded solely for sequence/structure/mask mapping or surface construction failures before prediction. No label prevalence or performance used. Every model variant uses the same retained cohort.",
                "complexes": diagnostics,
                "limitations": ["Uniform atom radii and sparse angular samples approximate solvent-accessible surfaces.",
                                "Curated CDR and surface masks differ from the whole-Fab pilot.",
                                "Euclidean neighborhoods replace true surface geodesics; pretrained surface encoder absent."]}
    path = root / "results/asep_surface_data_manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    print("saved", output, "complexes", len(converted), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--antigen-points", type=int, default=128)
    parser.add_argument("--antibody-points", type=int, default=64)
    parser.add_argument("--antigen-patches", type=int, default=16)
    parser.add_argument("--antibody-patches", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    prepare(Path(__file__).resolve().parents[2], args.antigen_points, args.antibody_points,
            args.antigen_patches, args.antibody_patches)
