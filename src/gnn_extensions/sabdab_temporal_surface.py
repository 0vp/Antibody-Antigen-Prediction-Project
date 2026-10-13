"""Portable, label-blind geometry and supervised cache for fresh SAbDab pairs.

Geometry uses each curated partner independently. This intentionally records the
Shrake--Rupley exposure approximation instead of claiming identity to AsEP's DSSP
mask. Native bound coordinates are accessed across partners only for labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import MMCIFParser, ShrakeRupley
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Structure import Structure
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree

from .asep_surface_data import sample_partner
from .data import AA, atoms_for
from .sabdab_temporal_data import digest


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def inputs(root):
    paths = {"candidates": root / "results/sabdab_temporal_candidates.json",
             "mapping_audit": root / "results/sabdab_temporal_mapping_audit.json",
             "sequence_jobs": root / "data/processed/sabdab_temporal_sequence_jobs.json",
             "sequence_groups": root / "results/sabdab_temporal_sequence_groups.json",
             "split": root / "results/sabdab_temporal_split.json"}
    records = {key: read_json(path) for key, path in paths.items()}
    records["candidates"] = {row["INSTANCE"]: row for row in records["candidates"]["selected"]}
    records["mapping_audit"] = {row["id"]: row for row in records["mapping_audit"]["rows"]}
    records["sequence_jobs"] = {row["id"]: row for row in records["sequence_jobs"]["jobs"]}
    return paths, records


def load_pair(path, row, audit, job):
    """Return all own protein residues and authoritative sequence positions."""
    raw = MMCIF2Dict(str(path))
    model = MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True).get_structure("pair", path)[0]
    protein_entities = {entity for entity, kind in zip(raw["_entity_poly.entity_id"], raw["_entity_poly.type"])
                        if kind == "polypeptide(L)"}
    lookup = {}
    fields = [raw[name] for name in ("_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
                                    "_atom_site.pdbx_PDB_ins_code", "_atom_site.label_seq_id",
                                    "_atom_site.label_entity_id")]
    for chain, number, insertion, position, entity in zip(*fields):
        if entity not in protein_entities or position in (".", "?"):
            continue
        key = (chain, int(number), "" if insertion in (".", "?") else insertion)
        value = int(position) - 1
        if key in lookup and lookup[key] != value:
            raise ValueError("Ambiguous author-to-polymer residue mapping")
        lookup[key] = value
    partners = {}
    for partner, chain_ids in (("ag", [row["antigen_chain"]]), ("ab", [row["Hchain"], row["Lchain"]])):
        all_residues, indices = [], []
        cdr = {}
        if partner == "ab":
            for name, offset in (("H", 0), ("L", len(job["heavy_sequence"]))):
                info = audit["partners"][name]
                for item in info["cdr_correspondence"]:
                    number, insertion = item["imgt_key"]
                    cdr[(info["chain"], int(number), insertion)] = offset + item["domain_sequence_index"]
        for chain_id in chain_ids:
            for residue in model[chain_id]:
                key = (chain_id, residue.id[1], residue.id[2].strip())
                if key not in lookup:
                    continue  # water/ligands are outside the selected protein entity
                position = lookup[key] if partner == "ag" else cdr.get(key, -1)
                if position >= 0:
                    sequence = job["antigen_sequence"] if partner == "ag" else job["heavy_sequence"] + job["light_sequence"]
                    if position >= len(sequence) or seq1(residue.resname) != sequence[position]:
                        raise ValueError(f"{partner} observed residue disagrees with authoritative sequence: {key}")
                all_residues.append(residue)
                indices.append(position)
        if not all_residues:
            raise ValueError(f"No observed protein residues for {partner}")
        if partner == "ab" and sorted(i for i in indices if i >= 0) != job["antibody_cdr_indices"]:
            raise ValueError("Martin/AbM node mapping is not exhaustive and unique")
        if partner == "ag" and len(set(indices)) != len(indices):
            raise ValueError("Duplicate observed antigen full-sequence position")
        partners[partner] = (all_residues, np.asarray(indices, dtype=np.int64))
    return partners


def own_partner_sasa(residues, n_points=100):
    """BioPython heavy-atom Shrake--Rupley; no other partner atoms present."""
    structure = Structure("isolated")
    model = Model(0)
    structure.add(model)
    chain_map, copied = {}, []
    for residue in residues:
        chain_id = residue.parent.id
        if chain_id not in chain_map:
            chain_map[chain_id] = Chain(chain_id)
            model.add(chain_map[chain_id])
        clone = residue.copy()
        for atom in list(clone):
            if atom.element.upper() in ("H", "D"):
                clone.detach_child(atom.id)
        if not len(clone):
            raise ValueError("Protein residue has no heavy atoms")
        chain_map[chain_id].add(clone)
        copied.append(clone)
    ShrakeRupley(probe_radius=1.4, n_points=n_points).compute(structure, level="R")
    return np.asarray([residue.sasa for residue in copied], dtype=np.float64)


def selected_nodes(residues, positions, indices):
    by_position = {int(position): residue for residue, position in zip(residues, positions) if position >= 0}
    selected = [by_position[index] for index in indices]
    if any("CA" not in residue for residue in selected):
        raise ValueError("A selected exposed/CDR residue lacks CA coordinates")
    node_lookup = {index: node for node, index in enumerate(indices)}
    owner = np.asarray([node_lookup.get(int(index), -1) for index in positions], dtype=np.int64)
    return selected, owner, np.asarray([residue["CA"].coord for residue in selected])


def intra_edges(residues, cutoff=4.5):
    """AsEP heavy-atom rule, including residue diagonal from distinct atoms."""
    atoms, owner = atoms_for(residues)
    atom_pairs = cKDTree(atoms).query_pairs(cutoff, output_type="ndarray")
    if not len(atom_pairs):
        return torch.empty((2, 0), dtype=torch.long)
    distances = np.linalg.norm(atoms[atom_pairs[:, 0]] - atoms[atom_pairs[:, 1]], axis=1)
    atom_pairs = atom_pairs[(distances > 0) & (distances < cutoff)]
    pairs = owner[atom_pairs]
    pairs = np.unique(np.concatenate([pairs, pairs[:, ::-1]]), axis=0)
    return torch.tensor(pairs.T.copy(), dtype=torch.long)


def contact_labels(antibody, antigen, cutoff=4.5):
    """Cross-partner bound pose is read only inside this supervision function."""
    b_atoms, b_owner = atoms_for(antibody)
    g_atoms, g_owner = atoms_for(antigen)
    distances = cKDTree(b_atoms).sparse_distance_matrix(cKDTree(g_atoms), cutoff, output_type="coo_matrix")
    keep = (distances.data > 0) & (distances.data < cutoff)
    pairs = np.unique(np.stack([b_owner[distances.row[keep]], g_owner[distances.col[keep]]], axis=-1), axis=0)
    edges = torch.tensor(pairs.T.copy(), dtype=torch.long)
    y_b, y_g = torch.zeros(len(antibody)), torch.zeros(len(antigen))
    y_b[edges[0]], y_g[edges[1]] = 1, 1
    return {"y_b": y_b, "y_g": y_g, "edge_index_bg": edges}


def geometry_for(path, row, audit, job):
    partners = load_pair(path, row, audit, job)
    ag_residues, ag_positions = partners["ag"]
    sasa = own_partner_sasa(ag_residues)
    ag_indices = sorted(ag_positions[sasa > 0].tolist())
    if not ag_indices:
        raise ValueError("No antigen residues with strictly positive own-partner SASA")
    mask_job = {**job, "antigen_surface_indices": ag_indices,
                "ag_node_sequence": "".join(job["antigen_sequence"][i] for i in ag_indices)}
    sample, selected = {"id": job["id"]}, {}
    b_indices = torch.tensor(job["antibody_cdr_indices"], dtype=torch.long)
    b_chain = (b_indices >= len(job["heavy_sequence"])).long()
    sample.update(seqpos_g=torch.tensor(ag_indices, dtype=torch.long),
                  chain_g=torch.zeros(len(ag_indices), dtype=torch.long),
                  seqpos_b=b_indices - b_chain * len(job["heavy_sequence"]), chain_b=b_chain)
    for partner, key, indices, sequence, points, patches in (
            ("ag", "g", ag_indices, mask_job["ag_node_sequence"], 128, 16),
            ("ab", "b", job["antibody_cdr_indices"], job["ab_node_sequence"], 64, 8)):
        residues, positions = partners[partner]
        nodes, owners, ca = selected_nodes(residues, positions, indices)
        selected[partner] = nodes
        seed = int.from_bytes(hashlib.sha256(f"{job['id']}/{partner}".encode()).digest()[:8], "little")
        surface, node_pos = sample_partner(residues, owners, ca, points, patches, seed)
        onehot = torch.tensor(np.eye(20)[[AA.index(letter) for letter in sequence]], dtype=torch.float32)
        if not torch.equal(onehot[surface["owner"]], surface["x_native25"][:, :20]):
            raise ValueError("Surface-owner amino acid feature mapping differs")
        sample[f"{partner}_surface"] = surface
        sample[f"node_pos_{key}"] = node_pos
        sample[f"onehot_{key}"] = onehot
        sample[f"edge_index_{key}"] = intra_edges(nodes)
    diagnostics = {"id": job["id"], "structure_sha256": digest(path),
                   "observed_antigen_residues": len(ag_residues), "full_antigen_length": len(job["antigen_sequence"]),
                   "antigen_surface_nodes": len(ag_indices), "antibody_cdr_nodes": len(job["antibody_cdr_indices"]),
                   "antigen_sampled_owners": len(sample["ag_surface"]["owner"].unique()),
                   "antibody_sampled_owners": len(sample["ab_surface"]["owner"].unique())}
    return sample, mask_job, diagnostics, selected


def source_hashes(root, paths):
    result = {key: digest(path) for key, path in paths.items()}
    for name in ("sabdab_temporal_surface.py", "sabdab_temporal_data.py", "antibody_numbering.py", "asep_surface_data.py", "data.py"):
        result[name] = digest(root / "src/gnn_extensions" / name)
    return result


def prepare_geometry(root):
    output = root / "data/processed/sabdab_temporal_geometry.pt"
    manifest_path = root / "results/sabdab_temporal_geometry_manifest.json"
    mask_jobs_path = root / "data/processed/sabdab_temporal_masked_jobs.json"
    if any(path.exists() for path in (output, manifest_path, mask_jobs_path)):
        raise FileExistsError("Refusing to overwrite geometry artifacts")
    paths, records = inputs(root)
    samples, jobs, rows, excluded = [], [], [], []
    for number, (identifier, job) in enumerate(records["sequence_jobs"].items(), 1):
        try:
            path = root / "data/raw/sabdab_temporal/structures" / f"{identifier}.cif"
            sample, mask_job, row, _ = geometry_for(path, records["candidates"][identifier], records["mapping_audit"][identifier], job)
            samples.append(sample)
            jobs.append(mask_job)
            rows.append(row)
        except Exception as error:
            excluded.append({"id": identifier, "reason": str(error)})
        if number % 10 == 0 or number == len(records["sequence_jobs"]):
            print("geometry", number, "successful", len(samples), "excluded", len(excluded), flush=True)
    retained = {sample["id"] for sample in samples}
    split = {name: [identifier for identifier in ids if identifier in retained] for name, ids in records["split"]["split"].items()}
    manifest = {"protocol": "Label-blind own-partner geometry on the frozen temporal cohort; no contacts, labels or task predictions used",
                "source_sha256": source_hashes(root, paths), "requested": len(records["sequence_jobs"]),
                "eligible": len(samples), "excluded": excluded, "split_counts": {key: len(value) for key, value in split.items()},
                "split": split, "complexes": rows,
                "exposure": {"algorithm": "BioPython ShrakeRupley", "probe_radius_angstrom": 1.4, "sphere_points": 100,
                             "threshold": "strictly positive own-protein heavy-atom ASA; equivalent sign criterion to RSA>0",
                             "limitation": "Portable approximation differs from released AsEP DSSP exposure masks; no DSSP-equivalence claim"},
                "graph_rule": "Selected-node heavy-atom 0<distance<4.5A, symmetric unique residue edges, including residue diagonals from distinct atoms",
                "surface": "Same existing approximate sampler: all own-protein heavy atoms occlude before owner masking; 3.1A spheres,18 directions,4000candidate cap,FPS128/64points,16/8patches; independent partner centering",
                "embedding_context": "Full authoritative SAbDab variable domains H/L separately; full antigen polymer sequence; masks after frozen PLM inference. Legacy AsEP sometimes includes short domain-terminal tails.",
                "label_policy": "No label construction or contact-based eligibility in this geometry stage"}
    torch.save({"samples": samples, "split": split, "source": manifest}, output)
    mask_jobs_path.write_text(json.dumps({"jobs": jobs, "source": manifest["source_sha256"]}, indent=2), encoding="utf8")
    manifest["geometry_cache_sha256"] = digest(output)
    manifest["masked_jobs_sha256"] = digest(mask_jobs_path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("geometry saved", output, "split", manifest["split_counts"], "excluded", excluded, flush=True)
    return manifest


def finalize(root, features_path):
    output = root / "data/processed/sabdab_temporal_surface.pt"
    manifest_path = root / "results/sabdab_temporal_surface_manifest.json"
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite final temporal cache")
    geometry_path = root / "data/processed/sabdab_temporal_geometry.pt"
    geometry_manifest_path = root / "results/sabdab_temporal_geometry_manifest.json"
    mask_jobs_path = root / "data/processed/sabdab_temporal_masked_jobs.json"
    geometry = torch.load(geometry_path, map_location="cpu", weights_only=False)
    provenance = read_json(geometry_manifest_path)
    if digest(geometry_path) != provenance["geometry_cache_sha256"] or digest(mask_jobs_path) != provenance["masked_jobs_sha256"]:
        raise ValueError("Frozen geometry artifacts changed")
    paths, records = inputs(root)
    if source_hashes(root, paths) != provenance["source_sha256"]:
        raise ValueError("Geometry sources changed before label/feature joining")
    feature_bundle = torch.load(features_path, map_location="cpu", weights_only=False)
    if not feature_bundle["source"]["full_sequence_output"]:
        raise ValueError("Full-sequence feature arrays are required")
    if feature_bundle["source"]["input_jobs_sha256"] != digest(paths["sequence_jobs"]):
        raise ValueError("Frozen feature job input differs")
    jobs = {job["id"]: job for job in read_json(mask_jobs_path)["jobs"]}
    if set(jobs) - set(feature_bundle["features"]):
        raise ValueError("Missing features; cohort must not silently change")
    structure_hashes = {row["id"]: row["structure_sha256"] for row in provenance["complexes"]}
    samples = []
    for base in geometry["samples"]:
        identifier = base["id"]
        job, features = jobs[identifier], feature_bundle["features"][identifier]
        path = root / "data/raw/sabdab_temporal/structures" / f"{identifier}.cif"
        if digest(path) != structure_hashes[identifier]:
            raise ValueError("Frozen numbered structure changed")
        partners = load_pair(path, records["candidates"][identifier], records["mapping_audit"][identifier], job)
        selected = {}
        for partner, indices in (("ab", job["antibody_cdr_indices"]), ("ag", job["antigen_surface_indices"])):
            selected[partner] = selected_nodes(*partners[partner], indices)[0]
        labels = contact_labels(selected["ab"], selected["ag"])
        labels["surface_y_g"] = labels["y_g"][base["ag_surface"]["owner"]]
        labels["coarse_y_g"] = labels["surface_y_g"][base["ag_surface"]["patch_neighbors"]].mean(-1)
        sample = {**base, "x_b": features["x_b_full"][job["antibody_cdr_indices"]].clone(),
                  "x_g": features["x_g_full"][job["antigen_surface_indices"]].clone(), "labels": labels}
        for key, width in (("b", 512), ("g", 480)):
            if sample[f"x_{key}"].shape != (len(sample[f"onehot_{key}"]), width) or not torch.isfinite(sample[f"x_{key}"]).all():
                raise ValueError("Feature schema or finite-value validation failed")
        samples.append(sample)
    source = {"geometry_manifest_sha256": digest(geometry_manifest_path), "geometry_cache_sha256": digest(geometry_path),
              "feature_cache_sha256": digest(features_path), "feature_provenance": feature_bundle["source"],
              "source_sha256": provenance["source_sha256"]}
    torch.save({"samples": samples, "split": geometry["split"], "source": source}, output)
    manifest = {"protocol": "Frozen temporal SAbDab cohort with supervision-only 0<4.5A heavy-atom contacts; no model predictions or external training",
                "source": source, "cache_sha256": digest(output), "complexes": len(samples),
                "split": geometry["split"], "split_counts": {key: len(value) for key, value in geometry["split"].items()},
                "geometry_manifest": str(geometry_manifest_path),
                "schema": "Matches AsEP surface cache; x_b512/x_g480,onehot20,intrapartner edges,node_pos,ag_surface/ab_surface.x_native25; all labels nested",
                "label_policy": "Bound cross-partner geometry only constructs nested y_b/y_g/edge_index_bg/surface_y_g/coarse_y_g. No label-based selection or prevalence tuning; no cross-partner coordinates stored as inputs."}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("final cache saved", output, "split", manifest["split_counts"], flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--features", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.finalize:
        finalize(args.root.resolve(), args.features or args.root / "data/processed/sabdab_temporal_full_features.pt")
    else:
        prepare_geometry(args.root.resolve())


if __name__ == "__main__":
    main()
