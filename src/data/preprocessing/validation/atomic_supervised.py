"""Audit every packaged supervised graph and independently check selected raw contacts."""

import argparse
import csv
import hashlib
import json
from collections import Counter

import gemmi
import numpy as np
from scipy.spatial.distance import cdist

from data.packaging.reader import ReleaseReader
from data.paths import data_root
from data.preprocessing.sabdab2.sources import source_collisions, source_file, storage_directory
from data.preprocessing.structures.chemistry import column
from data.preprocessing.structures.roles import resolve_roles


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_graph(graph, metadata, disulfide_issues=None):
    n, nr = len(graph["positions"]), len(metadata["residues"])
    require(graph["positions"].shape == (n, 3), "Coordinate shape")
    require(np.isfinite(graph["positions"]).all(), "Nonfinite coordinates")
    require(
        not {"contact_pairs", "epitope_labels", "strict_label_mask"} & set(graph),
        "Supervision in input graph",
    )
    rotation = np.asarray(metadata["input_rotation"])
    require(
        rotation.shape == (3, 3) and np.allclose(rotation.T @ rotation, np.eye(3)),
        "Invalid input rotation",
    )
    require(np.isclose(np.linalg.det(rotation), 1), "Improper input rotation")
    require(np.max(np.abs(graph["positions"].mean(axis=0))) < 0.005, "Uncentered input")
    for key in ["atomic_numbers", "atom_names", "atom_to_residue", "occupancy", "atom_sasa"]:
        require(graph[key].shape == (n,), f"Atom shape: {key}")
    require(np.all(graph["atomic_numbers"] > 1), "Non-heavy atom")
    require(np.all(graph["occupancy"] > 0), "Nonpositive occupancy retained")
    mapping = graph["atom_to_residue"]
    require(np.all((mapping >= 0) & (mapping < nr)), "Atom/residue bounds")
    require(len(np.unique(mapping)) == nr, "Empty resolved residue")
    for key in ["heavy_complete", "backbone_complete", "residue_sasa", "surface_mask"]:
        require(graph[key].shape == (nr,), f"Residue shape: {key}")
    require(np.isfinite(graph["atom_sasa"]).all(), "Nonfinite SASA")
    require(np.all(graph["atom_sasa"] >= 0), "Negative SASA")
    summed = np.bincount(mapping, weights=graph["atom_sasa"], minlength=nr)
    require(np.allclose(summed, graph["residue_sasa"], atol=0.002), "SASA aggregation")
    require(np.array_equal(graph["surface_mask"], graph["residue_sasa"] > 0), "Surface mask")
    for key in ["heavy_complete", "backbone_complete"]:
        require(
            np.array_equal(graph[key], [residue[key] for residue in metadata["residues"]]),
            f"Completeness metadata: {key}",
        )
    for chain_id, chain in metadata["chains"].items():
        sequence = chain["sequence"]
        inverse = [-1] * len(sequence)
        authors = set()
        for index, residue in enumerate(metadata["residues"]):
            if residue["chain_id"] != chain_id:
                continue
            position = residue["sequence_index"]
            require(0 <= position < len(sequence), "Sequence index bounds")
            require(inverse[position] == -1, "Duplicate residue/sequence position")
            require(position + 1 == residue["label_seq_id"], "Sequence index convention")
            require(sequence[position] == residue["one_letter"], "Residue sequence identity")
            inverse[position] = index
            authors.add(residue["author_chain_id"])
        require(chain["sequence_to_residue"] == inverse, "Inverse sequence mapping")
        digest = hashlib.sha256(sequence.encode()).hexdigest()
        require(chain["sequence_id"] == digest, "Inline sequence hash")
        require(metadata["sequence_hashes"][chain_id] == digest, "Chain sequence hash")
        require(chain["author_chain_ids"] == sorted(authors), "Author chain aliases")
    edges = graph["edge_index"]
    require(edges.ndim == 2 and edges.shape[0] == 2, "Edge shape")
    require(np.all((edges >= 0) & (edges < n)), "Edge bounds")
    require(np.all(edges[0] != edges[1]), "Self edge")
    codes = edges[0].astype(np.int64) * n + edges[1]
    reverse = edges[1].astype(np.int64) * n + edges[0]
    order = np.argsort(codes)
    ordered = codes[order]
    require(np.all(np.diff(ordered) > 0), "Duplicate graph edge")
    inverse_order = np.searchsorted(ordered, reverse)
    require(np.all(inverse_order < len(ordered)), "Missing reverse edge")
    require(np.array_equal(ordered[inverse_order], reverse), "Missing reverse edge")
    reverse_index = order[inverse_order]
    for key in ["edge_type", "edge_origin", "bond_order", "edge_distance"]:
        require(graph[key].shape == (edges.shape[1],), f"Edge attribute shape: {key}")
        require(np.array_equal(graph[key], graph[key][reverse_index]), f"Asymmetric {key}")
    covalent = graph["edge_type"] == 0
    spatial = graph["edge_type"] == 1
    require(np.all(covalent | spatial), "Unknown edge type")
    require(np.all(graph["edge_origin"][spatial] == 4), "Spatial edge provenance")
    require(np.isin(graph["edge_origin"][covalent], [0, 1, 2, 3]).all(), "Bond provenance")
    require(np.all(graph["bond_order"][spatial] == 0), "Spatial bond order")
    require(np.all(graph["bond_order"][covalent] > 0), "Covalent bond order")
    disulfide = (
        covalent
        & np.isin(graph["edge_origin"], [2, 3])
        & (graph["atom_names"][edges[0]] == "SG")
        & (mapping[edges[0]] != mapping[edges[1]])
    )
    degrees = np.bincount(edges[0, disulfide], minlength=n)
    ambiguous = np.flatnonzero(degrees > 1)
    if disulfide_issues is None:
        require(not len(ambiguous), "SG atom has multiple interresidue covalent partners")
    else:
        for atom in ambiguous:
            selected = np.flatnonzero(disulfide & (edges[0] == atom))
            disulfide_issues.append(
                {
                    "atom": int(atom),
                    "residue": metadata["residues"][int(mapping[atom])],
                    "partners": [
                        {
                            "atom": int(edges[1, index]),
                            "residue": metadata["residues"][int(mapping[edges[1, index]])],
                            "origin": int(graph["edge_origin"][index]),
                            "distance": float(graph["edge_distance"][index]),
                        }
                        for index in selected
                    ],
                }
            )
    for key in ["ambiguous_disulfide_candidate_pairs", "suppressed_disulfide_candidate_pairs"]:
        pairs = graph.get(key, np.empty((2, 0), dtype=np.int32))
        require(pairs.ndim == 2 and pairs.shape[0] == 2, f"Candidate shape: {key}")
        require(pairs.dtype.kind in "iu", f"Candidate index dtype: {key}")
        require(np.all((pairs >= 0) & (pairs < n)), f"Candidate bounds: {key}")
        require(np.all(pairs[0] < pairs[1]), f"Candidate ordering: {key}")
        require(np.all(graph["atom_names"][pairs] == "SG"), f"Candidate atom identity: {key}")
        pair_codes = pairs[0].astype(np.int64) * n + pairs[1]
        require(len(np.unique(pair_codes)) == len(pair_codes), f"Duplicate candidates: {key}")
        require(
            not np.isin(pair_codes, codes[covalent]).any(), f"Invented covalent candidate: {key}"
        )
        require(
            np.all(
                np.linalg.norm(graph["positions"][pairs[0]] - graph["positions"][pairs[1]], axis=1)
                <= 2.3001
            ),
            f"Candidate distance: {key}",
        )
    distances = np.linalg.norm(graph["positions"][edges[0]] - graph["positions"][edges[1]], axis=1)
    require(np.allclose(distances, graph["edge_distance"], atol=0.0005), "Edge geometry")
    require(np.all(graph["edge_distance"][spatial] <= 5.00001), "Spatial edge cutoff")
    require(
        np.all(
            (graph["edge_distance"][covalent] > 0.65) & (graph["edge_distance"][covalent] < 2.6)
        ),
        "Covalent geometry",
    )
    # At most 32 choices per atom before undirected union, not a hard degree cap.
    require(int(spatial.sum()) <= 64 * n, "Symmetric-neighbor union size")
    return n, nr, int(edges.shape[1])


def audit_labels(ab, ag, abmeta, agmeta, labels, cdr):
    nr_ab, nr_ag = len(abmeta["residues"]), len(agmeta["residues"])
    pairs = labels["contact_pairs"]
    require(pairs.ndim == 2 and pairs.shape[0] == 2, "Contact shape")
    require(np.all((pairs[0] >= 0) & (pairs[0] < nr_ab)), "Antibody contact bounds")
    require(np.all((pairs[1] >= 0) & (pairs[1] < nr_ag)), "Antigen contact bounds")
    require(
        len(np.unique(pairs[0].astype(np.int64) * nr_ag + pairs[1])) == pairs.shape[1],
        "Duplicate contact pair",
    )
    expected = np.zeros(nr_ag, dtype=bool)
    expected[pairs[1]] = True
    require(np.array_equal(expected, labels["epitope_labels"]), "Epitope/contact OR")
    positions = {}
    for residue in abmeta["residues"]:
        positions.setdefault(residue["chain_id"], set()).add(residue["sequence_index"])
    internal = all(len(p) == max(p) - min(p) + 1 for p in positions.values())
    complete = bool(ab["heavy_complete"].all() and internal)
    strict = expected | (ag["heavy_complete"] & complete)
    require(np.array_equal(strict, labels["strict_label_mask"]), "Strict negative mask")
    require(bool(labels["antibody_heavy_complete"]) == complete, "Antibody completeness label")
    require(bool(labels["antibody_internal_sequence_complete"]) == internal, "Internal gap mask")
    require(
        np.array_equal(labels["antigen_heavy_complete"], ag["heavy_complete"]), "Ag completeness"
    )
    require(
        labels["observed_residue_mask"].shape == (nr_ag,) and labels["observed_residue_mask"].all(),
        "Observed label mask",
    )
    require(
        bool(labels["strict_mask_has_negatives"]) == bool(np.any(strict & ~expected)),
        "Negative-mask diagnostic",
    )
    require(cdr["cdr_region"].shape == (nr_ab,), "CDR shape")
    require(np.isin(cdr["cdr_region"], np.arange(-1, 7)).all(), "CDR region values")
    require(np.array_equal(cdr["cdr_mapping_known"], cdr["cdr_region"] >= 0), "CDR unknown mask")
    require(np.array_equal(cdr["cdr_mask"], cdr["cdr_region"] > 0), "CDR region mask")
    return int(np.sum(expected & ~ag["surface_mask"])), int(np.sum(strict & ~expected))


def raw_coordinates(block, graph, metadata):
    """Read selected atoms directly from CIF, without calling the structure parser."""
    names = [
        "label_asym_id",
        "label_seq_id",
        "label_atom_id",
        "label_alt_id",
        "auth_asym_id",
        "pdbx_PDB_model_num",
        "occupancy",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    ]
    cols = {name: column(block, "_atom_site." + name) for name in names}
    first = cols["pdbx_PDB_model_num"][0]
    selected = {}
    for index, model in enumerate(cols["pdbx_PDB_model_num"]):
        if model != first or cols["label_seq_id"][index] in (".", "?"):
            continue
        if float(cols["occupancy"][index]) <= 0:
            continue
        key = (
            cols["label_asym_id"][index],
            int(cols["label_seq_id"][index]),
            cols["label_atom_id"][index],
            cols["label_alt_id"][index],
        )
        require(key not in selected, "Duplicate source atom identity")
        selected[key] = index
    xyz = []
    for atom, residue_index in enumerate(graph["atom_to_residue"]):
        residue = metadata["residues"][int(residue_index)]
        prefix = (residue["chain_id"], residue["label_seq_id"], str(graph["atom_names"][atom]))
        candidates = [
            selected[prefix + (alt,)]
            for alt in {".", "?", residue["altloc"]}
            if prefix + (alt,) in selected
        ]
        require(len(candidates) == 1, "Ambiguous/missing selected source atom")
        index = candidates[0]
        require(cols["auth_asym_id"][index] == residue["author_chain_id"], "Atom author identity")
        require(
            abs(float(cols["occupancy"][index]) - graph["occupancy"][atom]) < 1e-6,
            "Source occupancy",
        )
        xyz.append([float(cols[name][index]) for name in ["Cartn_x", "Cartn_y", "Cartn_z"]])
    xyz = np.asarray(xyz)
    rotated = (xyz - xyz.mean(axis=0)) @ np.asarray(metadata["input_rotation"]).T
    error = float(np.max(np.abs(rotated - graph["positions"])))
    require(error < 0.0001, "Source/input coordinate correspondence")
    return xyz, error


def independent_contacts(abxyz, agxyz, ab, ag):
    """Use blockwise dense distances rather than production's KD-tree implementation."""
    pairs = set()
    minimum = float("inf")
    for offset in range(0, len(abxyz), 256):
        distances = cdist(abxyz[offset : offset + 256], agxyz)
        minimum = min(minimum, float(distances.min()))
        rows, columns = np.nonzero(distances <= 4.0)
        pairs.update(
            zip(
                ab["atom_to_residue"][rows + offset].tolist(),
                ag["atom_to_residue"][columns].tolist(),
                strict=True,
            )
        )
    return pairs, minimum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    raw = root / "raw/sabdab2/0.2.0/extracted/splits_final"
    manifest = release / "manifests/examples.jsonl"
    records = [json.loads(line) for line in manifest.open()]
    build = [json.loads(line) for line in (release / "manifests/sabdab2.jsonl").open()]
    with (raw / "abag_split.csv").open() as stream:
        source = {
            row["INSTANCE"]: row
            for row in csv.DictReader(stream)
            if "PROTEIN" in row["agtypes"].split("/")
        }
    require(len(source) == len(build) == 6155, "Source/build count")
    require(len(records) == 6150, "Packaged complete count")
    require(
        all(record.get("graph_policy_version") == 2 for record in records), "Stale graph policy"
    )
    require(len({r["example_id"] for r in build}) == 6155, "Duplicate build identity")
    require(len({r["example_id"] for r in records}) == 6150, "Duplicate packaged identity")
    require({r["example_id"] for r in build} == set(source), "Source/build membership")
    quarantine = [r for r in build if r["status"] == "excluded"]
    require(len(quarantine) == 5, "Quarantine count")
    collisions = source_collisions(raw) & set(source)
    by_id = {r["example_id"]: r for r in records}
    require(
        all(by_id[i]["case_collision_source_verified"] for i in collisions),
        "Source collision not rebuilt",
    )
    all_negative = {r["example_id"] for r in records if r["epitope_residues"] == 0}
    require(len(all_negative) == 7, "All-negative observations were filtered")
    chosen = set(all_negative)
    for split in ["train", "validation", "test"]:
        eligible = sorted(
            (r for r in records if r["split"] == split), key=lambda r: r["example_id"]
        )
        chosen.update(r["example_id"] for r in eligible[:3])
        chosen.add(max(eligible, key=lambda r: r["antigen_atoms"])["example_id"])
    chosen.update(sorted(collisions)[:8])
    chosen.update(
        i
        for i in ["pdb_00009djw_D_+", "pdb_00009djw_d_+", "pdb_00009djw_V_+", "pdb_00009djw_v_+"]
        if i in by_id
    )
    embedding_directory = release / "shared/embeddings"
    links = {}
    for line in (embedding_directory / "sequence_links.jsonl").open():
        link = json.loads(line)
        key = (link["example_id"], link["role"], link["label_chain_id"])
        require(key not in links, "Duplicate sequence link")
        links[key] = link
    require({key[0] for key in links} == set(by_id), "Sequence-link membership")
    catalog = {
        json.loads(line)["sequence_id"] for line in (embedding_directory / "sequences.jsonl").open()
    }
    totals = Counter()
    samples = []
    disulfide_findings = []
    with ReleaseReader(release, max_open=64) as reader:
        for index, record in enumerate(sorted(records, key=lambda r: r["split"]), 1):
            identifier = record["example_id"]
            try:
                items = {key: reader.read_artifact(ref) for key, ref in record["artifacts"].items()}
                for role in ["antibody", "antigen"]:
                    issues = []
                    counts = audit_graph(items[role], items[role + "_metadata"], issues)
                    if issues:
                        disulfide_findings.append(
                            {"example_id": identifier, "role": role, "issues": issues}
                        )
                    for kind in ["ambiguous", "suppressed"]:
                        field = kind + "_disulfide_candidate_pairs"
                        count = items[role].get(field, np.empty((2, 0))).shape[1]
                        require(
                            record["disulfide_candidates"][role][kind] == count,
                            "Candidate count provenance",
                        )
                        totals[kind + "_disulfide_candidate_pairs"] += count
                        totals["graphs_with_" + kind + "_disulfide_candidates"] += int(count > 0)
                    for chain_id, chain in items[role + "_metadata"]["chains"].items():
                        link = links[(identifier, role, chain_id)]
                        require(link["sequence_id"] == chain["sequence_id"], "Graph/sequence link")
                        require(
                            link["author_chain_ids"] == chain["author_chain_ids"],
                            "Graph/link author chain aliases",
                        )
                        require(chain["sequence_id"] in catalog, "Missing embedding catalog input")
                        totals["sequence_links"] += 1
                    for key, count in zip(["atoms", "residues", "edges"], counts, strict=True):
                        totals[key] += count
                require(
                    not np.allclose(
                        items["antibody_metadata"]["input_rotation"],
                        items["antigen_metadata"]["input_rotation"],
                    ),
                    "Partners retain shared input orientation",
                )
                for kind, flag in [
                    ("ambiguous", "ambiguous_disulfide_candidates_not_assigned"),
                    ("suppressed", "disulfide_candidates_suppressed_by_explicit_connectivity"),
                ]:
                    present = any(
                        record["disulfide_candidates"][role][kind] > 0
                        for role in ["antibody", "antigen"]
                    )
                    require(
                        (flag in record.get("quality_flags", [])) == present,
                        "Disulfide quality-flag provenance",
                    )
                require(
                    not (
                        {r["author_chain_id"] for r in items["antibody_metadata"]["residues"]}
                        & {r["author_chain_id"] for r in items["antigen_metadata"]["residues"]}
                    ),
                    "Partner role overlap",
                )
                buried, negatives = audit_labels(
                    items["antibody"],
                    items["antigen"],
                    items["antibody_metadata"],
                    items["antigen_metadata"],
                    items["labels"],
                    items["cdr"],
                )
                regions = items["cdr"]["cdr_region"]
                authors = np.asarray(
                    [
                        residue["author_chain_id"]
                        for residue in items["antibody_metadata"]["residues"]
                    ]
                )
                resolution = record["role_resolution"]
                for role, low, high in [("H", 1, 3), ("L", 4, 6)]:
                    annotated = source[identifier][role + "chain"]
                    actual = resolution["aliases"].get(annotated, annotated)
                    require(
                        np.all(authors[(regions >= low) & (regions <= high)] == actual),
                        f"CDR {role} role correspondence",
                    )
                for group in resolution["ambiguous_identical_chain_sets"]:
                    if group["role"] == "antibody":
                        require(
                            not np.any(
                                items["cdr"]["cdr_mapping_known"]
                                & np.isin(authors, group["actual"])
                            ),
                            "Ambiguous antibody CDR assignment",
                        )
                totals["positive_residues_outside_surface_mask"] += buried
                totals["examples_without_strict_negatives"] += int(negatives == 0)
                totals["unknown_cdr_residues"] += int(np.sum(~items["cdr"]["cdr_mapping_known"]))
                totals["known_cdr_residues"] += int(items["cdr"]["cdr_mapping_known"].sum())
                totals["complete_examples"] += 1
                if identifier in chosen:
                    path = source_file(raw, identifier)
                    require(
                        hashlib.sha256(path.read_bytes()).hexdigest() == record["source_sha256"],
                        "Source checksum mismatch",
                    )
                    block = gemmi.cif.read_file(str(path)).sole_block()
                    roles, _ = resolve_roles(block, source[identifier])
                    require(
                        roles["antibody"] == record["antibody_chains"]
                        and roles["antigen"] == record["antigen_chains"],
                        "Source role mismatch",
                    )
                    abxyz, aberr = raw_coordinates(
                        block, items["antibody"], items["antibody_metadata"]
                    )
                    agxyz, agerr = raw_coordinates(
                        block, items["antigen"], items["antigen_metadata"]
                    )
                    expected, minimum = independent_contacts(
                        abxyz, agxyz, items["antibody"], items["antigen"]
                    )
                    observed = set(map(tuple, items["labels"]["contact_pairs"].T.tolist()))
                    require(expected == observed, "Independent raw 4A contacts disagree")
                    samples.append(
                        {
                            "example_id": identifier,
                            "split": record["split"],
                            "case_collision": identifier in collisions,
                            "minimum_heavy_atom_distance": minimum,
                            "contact_pairs": len(expected),
                            "maximum_coordinate_error": max(aberr, agerr),
                        }
                    )
            except Exception as error:
                raise ValueError(f"{identifier}: {error}") from error
            if index % 500 == 0:
                print(index, "packaged examples audited", flush=True)
    recovery = json.loads((storage_directory(raw) / "recovery.json").read_text())
    require(totals["sequence_links"] == len(links), "Extra sequence links")
    report = {
        "status": "failed" if disulfide_findings else "passed",
        "disulfide_ambiguities": disulfide_findings,
        "manifest_path": manifest.relative_to(release).as_posix(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "source_examples": len(source),
        "processed_examples": len(records),
        "quarantined_examples": len(quarantine),
        "sequence_catalog_count": len(catalog),
        "sequence_link_count": len(links),
        "all_negative_examples": sorted(all_negative),
        "source_collision_ids_rebuilt": sorted(collisions),
        "source_recovery": recovery,
        "split_counts": dict(Counter(r["split"] for r in records)),
        "totals": dict(totals),
        "independent_raw_contact_samples": sorted(samples, key=lambda r: r["example_id"]),
        "checks": [
            "all packaged artifact SHA256 checksums",
            "atom/residue/sequence identities and inverses",
            "finite heavy atoms and positive occupancy",
            "isolated-partner SASA aggregation",
            "covalent/spatial edges, origins, reversal symmetry and geometric cutoffs",
            "unique interresidue covalent partner per cysteine SG",
            "explicit bounds and provenance for ambiguous disulfide candidates",
            "contact OR, completeness and conservative negative masks",
            "explicit CDR unknown masks",
            "independent raw-CIF coordinates and dense 4A contacts on stratified samples",
        ],
        "limitations": [
            "Literature-aligned preprocessing is not evidence of achieved SOTA model performance.",
            "Independent raw contact reconstruction is stratified, not exhaustive.",
            "Surface exclusions and positives-only strict masks need explicit metric handling.",
        ],
    }
    (release / "reports/atomic-supervised-audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ["independent_raw_contact_samples", "source_recovery"]
            },
            indent=2,
        )
    )
    if disulfide_findings:
        raise ValueError("Packaged graphs retain ambiguous covalent SG assignments")


if __name__ == "__main__":
    main()
