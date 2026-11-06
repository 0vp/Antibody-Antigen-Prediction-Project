"""Independently reconstruct and audit published native-centered chi1 views.

This verifier does not import augmentation generation or its geometry guards.
Run on the compute worker after the production manifest has been frozen.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import freesasa
import gemmi
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from data.packaging.reader import ReleaseReader
from data.paths import data_root
from data.preprocessing.sabdab2.sources import source_file

SIDECHAINS = {
    "ARG": "CB CG CD NE CZ NH1 NH2",
    "ASN": "CB CG OD1 ND2",
    "ASP": "CB CG OD1 OD2",
    "GLN": "CB CG CD OE1 NE2",
    "GLU": "CB CG CD OE1 OE2",
    "HIS": "CB CG ND1 CD2 CE1 NE2",
    "ILE": "CB CG1 CG2 CD1",
    "LEU": "CB CG CD1 CD2",
    "LYS": "CB CG CD CE NZ",
    "MET": "CB CG SD CE",
    "PHE": "CB CG CD1 CD2 CE1 CE2 CZ",
    "SER": "CB OG",
    "THR": "CB OG1 CG2",
    "TRP": "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    "TYR": "CB CG CD1 CD2 CE1 CE2 CZ OH",
    "VAL": "CB CG1 CG2",
}
RADII = {6: 1.70, 7: 1.55, 8: 1.52, 16: 1.80, 34: 1.90}
NONMETALS = {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 52, 53, 54}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
READERS = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def column(block, name):
    return [v if v in (".", "?") else gemmi.cif.as_string(v) for v in block.find_values(name)]


def source_table(block):
    fields = (
        "type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_seq_id "
        "auth_seq_id pdbx_PDB_ins_code pdbx_PDB_model_num occupancy Cartn_x Cartn_y Cartn_z"
    ).split()
    columns = {name: column(block, "_atom_site." + name) for name in fields}
    first = columns["pdbx_PDB_model_num"][0]
    result = []
    for i in range(len(columns["type_symbol"])):
        value = {name: columns[name][i] for name in fields}
        if value["pdbx_PDB_model_num"] != first or float(value["occupancy"]) <= 0:
            continue
        z = gemmi.Element(value["type_symbol"]).atomic_number
        if z <= 1:
            continue
        value.update(
            index=i,
            z=z,
            xyz=np.asarray([float(value[key]) for key in ("Cartn_x", "Cartn_y", "Cartn_z")]),
        )
        require(np.isfinite(value["xyz"]).all(), "Nonfinite source coordinates")
        result.append(value)
    return result


def map_source(table, graph, metadata):
    lookup = defaultdict(list)
    for row in table:
        lookup[(row["label_asym_id"], row["label_seq_id"], row["label_atom_id"])].append(row)
    coordinates, selected = [], set()
    for index, name in enumerate(graph["atom_names"]):
        residue = metadata["residues"][int(graph["atom_to_residue"][index])]
        candidates = [
            row
            for row in lookup[(residue["chain_id"], str(residue["label_seq_id"]), str(name))]
            if row["label_alt_id"] in (".", "?", residue["altloc"])
            and row["label_comp_id"] == residue["name"]
        ]
        require(len(candidates) == 1, f"Nonunique source atom correspondence: {residue}:{name}")
        row = candidates[0]
        require(row["z"] == graph["atomic_numbers"][index], "Source element correspondence")
        coordinates.append(row["xyz"])
        selected.add(row["index"])
    require(len(selected) == len(coordinates), "Duplicate source atom mapping")
    coordinates = np.asarray(coordinates)
    expected = (coordinates - coordinates.mean(axis=0)) @ np.asarray(metadata["input_rotation"]).T
    error = float(np.max(np.abs(expected - graph["positions"])))
    require(error <= 2e-4, f"Canonical common-frame correspondence error: {error}")
    return coordinates, selected, error


def environment(table, represented):
    groups = defaultdict(list)
    for row in table:
        key = tuple(
            row[k] for k in ("label_asym_id", "label_seq_id", "auth_seq_id", "pdbx_PDB_ins_code")
        )
        groups[key].append(row)
    context = []
    for values in groups.values():
        components = {row["label_comp_id"] for row in values}
        # Accepted views must not have an unresolved microheterogeneous context.
        require(len(components) == 1, "Microheterogeneous source context")
        alternatives = sorted({row["label_alt_id"] for row in values} - {".", "?"})
        chosen = (
            min(
                alternatives,
                key=lambda alt: (
                    -sum(float(row["occupancy"]) for row in values if row["label_alt_id"] == alt),
                    alt,
                ),
            )
            if alternatives
            else "."
        )
        selected = [row for row in values if row["label_alt_id"] in (".", "?", chosen)]
        require(
            len({row["label_atom_id"] for row in selected}) == len(selected),
            "Duplicate source environment atom",
        )
        context.extend(row for row in selected if row["index"] not in represented)
    return (
        np.asarray([row["xyz"] for row in context], dtype=np.float64).reshape(-1, 3),
        np.asarray([row["z"] for row in context], dtype=np.int16),
    )


def protected_sites(block):
    result = set()
    kinds = column(block, "_struct_conn.conn_type_id")
    for index, kind in enumerate(kinds):
        if not (kind.startswith("covale") or kind in ("disulf", "metalc")):
            continue
        endpoints = []
        for side in (1, 2):
            chains = column(block, f"_struct_conn.ptnr{side}_label_asym_id")
            positions = column(block, f"_struct_conn.ptnr{side}_label_seq_id")
            if (
                chains
                and positions
                and chains[index] not in (".", "?", "")
                and positions[index] not in (".", "?", "")
            ):
                endpoints.append((chains[index], positions[index]))
        if len(endpoints) != 2 or len(set(endpoints)) > 1:
            result.update(endpoints)
    return result


def connectivity(graph):
    adjacency = [set() for _ in graph["positions"]]
    bonds = {}
    for index in np.flatnonzero(graph["edge_type"] == 0):
        i, j = map(int, graph["edge_index"][:, index])
        adjacency[i].add(j)
        bonds[i, j] = (float(graph["bond_order"][index]), int(graph["edge_origin"][index]))
    return adjacency, bonds


def contact_pairs(ab, ag, abmap, agmap):
    result = set()
    for i, js in enumerate(cKDTree(ab).query_ball_tree(cKDTree(ag), 4.0)):
        result.update((int(abmap[i]), int(agmap[j])) for j in js)
    return result


def check_clashes(native, proposed, moved, numbers, topologies, offsets):
    radii = np.asarray([RADII.get(int(z), gemmi.Element(int(z)).vdw_r) for z in numbers])
    require(np.isfinite(radii).all() and np.all(radii > 0), "Unsupported physical radius")
    ignored = {}
    for adjacency, offset in zip(topologies, offsets, strict=True):
        for i, direct in enumerate(adjacency):
            local = {i, *direct}
            for j in direct:
                local |= adjacency[j]
            ignored[i + offset] = {j + offset for j in local}
    tree = cKDTree(proposed)
    seen = set()
    maximum = worsening = 0.0
    for i in moved:
        for j in tree.query_ball_point(proposed[i], float(radii[i] + radii.max() - 0.4 + 1e-6)):
            if j in ignored.get(int(i), {int(i)}):
                continue
            pair = tuple(sorted((int(i), int(j))))
            if pair in seen:
                continue
            seen.add(pair)
            after = float(radii[i] + radii[j] - np.linalg.norm(proposed[i] - proposed[j]))
            if after <= 0.4 + 1e-8:
                continue
            before = float(radii[i] + radii[j] - np.linalg.norm(native[i] - native[j]))
            maximum = max(maximum, after)
            worsening = max(worsening, after - before)
            require(before > 0.4 and after <= before + 0.0200001, "New/worsened severe clash")
    return maximum, worsening


def spatial_policy(graph, xyz, bonds):
    tree = cKDTree(xyz)
    expected = set()
    limits = {}
    truncated = 0
    for i, js in enumerate(tree.query_ball_point(xyz, 5.0)):
        ids = np.asarray([j for j in js if j != i and (i, j) not in bonds], dtype=np.int32)
        distances = np.linalg.norm(xyz[ids] - xyz[i], axis=1)
        order = np.lexsort((ids, distances))
        ids, distances = ids[order], distances[order]
        truncated += max(0, len(ids) - 32)
        if len(ids) >= 32:
            limits[i] = float(distances[31])
        expected.update(tuple(sorted((i, int(j)))) for j in ids[:32])
    actual = {
        tuple(sorted(map(int, pair))) for pair in graph["edge_index"][:, graph["edge_type"] == 1].T
    }
    differences = expected ^ actual
    for i, j in differences:
        distance = float(np.linalg.norm(xyz[i] - xyz[j]))
        require(
            any(abs(distance - limits.get(k, -100)) <= 1e-7 for k in (i, j)),
            "Spatial nearest32 union differs beyond numerical distance ties",
        )
    require(int(graph["truncated_directed_neighbors"]) == truncated, "Truncation count differs")
    return len(differences)


def audit_parent(task):
    parent, variants, root_string, sample_ids, expected_config = task
    root = Path(root_string)
    release = root / "releases/v0.1.0-draft"
    reader = READERS.setdefault(str(release), ReleaseReader(release, max_open=8))
    output = Counter()
    metrics = defaultdict(float)
    try:
        source = source_file(
            root / "raw/sabdab2/0.2.0/extracted/splits_final", parent["example_id"]
        )
        require(sha(source) == parent["source_sha256"], "Pinned source digest differs")
        block = gemmi.cif.read_file(str(source)).sole_block()
        table = source_table(block)
        graphs = {
            role: reader.read_artifact(parent["artifacts"][role])
            for role in ("antibody", "antigen")
        }
        metadata = {
            role: reader.read_artifact(parent["artifacts"][role + "_metadata"]) for role in graphs
        }
        coordinates, represented = {}, set()
        adjacency, bonds = {}, {}
        for role in graphs:
            coordinates[role], selected, error = map_source(table, graphs[role], metadata[role])
            represented |= selected
            metrics["maximum_canonical_coordinate_error"] = max(
                metrics["maximum_canonical_coordinate_error"], error
            )
            adjacency[role], bonds[role] = connectivity(graphs[role])
        context, context_elements = environment(table, represented)
        protected = protected_sites(block)
        labels = reader.read_artifact(parent["artifacts"]["labels"])
        native_pairs = contact_pairs(
            coordinates["antibody"],
            coordinates["antigen"],
            graphs["antibody"]["atom_to_residue"],
            graphs["antigen"]["atom_to_residue"],
        )
        require(
            native_pairs == set(map(tuple, labels["contact_pairs"].T)),
            "Raw native contacts differ from canonical labels",
        )
        for variant in variants:
            role = variant["variant_role"]
            other = "antigen" if role == "antibody" else "antibody"
            require(variant["parent_id"] == parent["example_id"], "Wrong parent")
            require(
                variant["embedding_parent_id"] == parent["example_id"], "Wrong embedding ancestry"
            )
            require(variant["split"] == parent["split"] == "train", "Nontraining descendant")
            require(variant["source_kind"] == "augmented", "Wrong source kind")
            require(variant["augmentation_method"] == "sidechain-chi1-v1", "Wrong method")
            require(variant["group_id"] == parent["group_id"], "Changed sequence group")
            for key, reference in parent["artifacts"].items():
                if key not in (role, role + "_metadata"):
                    require(variant["artifacts"][key] == reference, "Changed inherited artifact")
            value = reader.read_artifact(variant["artifacts"][role])
            mapping = reader.read_artifact(variant["artifacts"][role + "_metadata"])
            provenance = reader.read_artifact(variant["artifacts"]["augmentation_provenance"])
            require(mapping["residues"] == metadata[role]["residues"], "Changed residue mapping")
            require(mapping["chains"] == metadata[role]["chains"], "Changed sequence mapping")
            require(
                mapping["input_rotation"] == metadata[role]["input_rotation"],
                "Changed input rotation",
            )
            require(
                provenance["source_sha256"] == parent["source_sha256"], "Wrong provenance source"
            )
            require(provenance["parent_id"] == parent["example_id"], "Wrong provenance parent")
            require(provenance["variant_role"] == role, "Wrong provenance role")
            require(provenance["config"] == expected_config, "Wrong view configuration")
            require(provenance["method"] == "sidechain-chi1-v1", "Wrong provenance method")
            seed = hashlib.sha256(
                (variant["example_id"] + ":" + str(expected_config["seed"])).encode()
            ).hexdigest()[:16]
            require(
                variant["seed_hex"] == provenance["seed_hex"] == seed, "Wrong deterministic seed"
            )
            require(
                provenance["environment_heavy_atoms"] == len(context), "Environment scope count"
            )
            require(1 <= provenance["attempts"] <= 24, "Invalid bounded attempt count")
            require(1 <= len(provenance["changes"]) <= 8, "Invalid changed residue count")
            selected_pool = provenance["selected_site_pool"]
            require(selected_pool == variant["selected_site_pool"], "Site-pool provenance")
            output["pool_" + selected_pool] += 1
            output["role_" + role] += 1
            preferred_mask = (
                reader.read_artifact(parent["artifacts"]["cdr"])["cdr_mask"]
                if role == "antibody"
                else graphs[role]["surface_mask"]
            )
            xyz = coordinates[role].copy()
            moved, residues = set(), set()
            external = np.concatenate((context, coordinates[other]))
            metal = context[[int(z) not in NONMETALS for z in context_elements]]
            for change in provenance["changes"]:
                rid = change["residue_index"]
                residue = metadata[role]["residues"][rid]
                require(residue == change["residue"], "Changed residue provenance identity")
                if selected_pool != "all_safe_sites":
                    require(
                        bool(preferred_mask[rid]), "Selected site outside declared preferred pool"
                    )
                require(rid not in residues, "Repeated site")
                residues.add(rid)
                require(
                    residue["name"] in SIDECHAINS and residue["heavy_complete"], "Unsafe residue"
                )
                site = (residue["chain_id"], str(residue["label_seq_id"]))
                require(site not in protected, "Moved source crosslink/metal endpoint")
                lookup = {
                    str(name): i
                    for i, name in enumerate(graphs[role]["atom_names"])
                    if graphs[role]["atom_to_residue"][i] == rid
                }
                require(
                    set(SIDECHAINS[residue["name"]].split()) | {"N", "CA", "C", "O"}
                    <= lookup.keys(),
                    "Incomplete standard sidechain",
                )
                ca, cb = lookup["CA"], lookup["CB"]
                require(change["axis"] == [ca, cb], "Invalid chi1 axis")
                component, todo = set(), [cb]
                while todo:
                    node = todo.pop()
                    if node in component:
                        continue
                    component.add(node)
                    todo.extend(
                        j
                        for j in adjacency[role][node]
                        if {node, j} != {ca, cb} and j not in component
                    )
                expected_moved = component - {cb}
                require(
                    ca not in component and expected_moved == set(change["moved_atoms"]),
                    "Nonbridge or incomplete distal component",
                )
                require(
                    expected_moved
                    == {lookup[n] for n in SIDECHAINS[residue["name"]].split() if n != "CB"},
                    "Unexpected sidechain component",
                )
                ids = np.asarray(sorted(expected_moved), dtype=np.int32)
                require(
                    not any(str(graphs[role]["atom_names"][i]) in BACKBONE for i in ids),
                    "Moved backbone atom",
                )
                local_tree = cKDTree(coordinates[role])
                require(
                    not any(
                        any(graphs[role]["atom_to_residue"][j] != rid for j in neighbors)
                        for neighbors in local_tree.query_ball_point(xyz[ids], 1.9)
                    ),
                    "Moved same-partner interresidue ultrashort-contact site",
                )
                if len(external):
                    require(
                        not any(cKDTree(external).query_ball_point(xyz[ids], 1.9)),
                        "Moved source ultrashort-contact site",
                    )
                if len(metal):
                    require(
                        not any(cKDTree(metal).query_ball_point(xyz[ids], 3.0)),
                        "Moved nearby metal-coordinating site",
                    )
                angle = float(change["angle_degrees"])
                require(np.isfinite(angle) and 2 <= abs(angle) <= 15, "Invalid angle")
                axis = xyz[cb] - xyz[ca]
                require(np.linalg.norm(axis) > 1e-8, "Degenerate axis")
                rotation = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.deg2rad(angle))
                xyz[ids] = rotation.apply(xyz[ids] - xyz[cb]) + xyz[cb]
                moved.update(ids)
            moved = np.asarray(sorted(moved), dtype=np.int32)
            fixed = np.ones(len(xyz), dtype=bool)
            fixed[moved] = False
            require(np.array_equal(xyz[fixed], coordinates[role][fixed]), "Moved fixed source atom")
            displacement = np.linalg.norm(xyz[moved] - coordinates[role][moved], axis=1)
            rmsd, maximum = float(np.sqrt(np.mean(displacement**2))), float(displacement.max())
            require(rmsd >= 0.05 - 1e-8 and maximum <= 1.5 + 1e-8, "Wrong displacement magnitude")
            require(abs(rmsd - provenance["changed_atom_rmsd_angstrom"]) < 1e-7, "RMSD provenance")
            require(
                abs(maximum - provenance["maximum_atom_displacement_angstrom"]) < 1e-7,
                "Maximum displacement provenance",
            )
            rotation = np.asarray(metadata[role]["input_rotation"])
            expected = ((xyz - xyz.mean(axis=0)).astype(np.float32) @ rotation.T).astype(np.float32)
            error = float(np.max(np.abs(expected - value["positions"])))
            require(error <= 2e-4, f"Torsion replay/output mismatch: {error}")
            metrics["maximum_variant_coordinate_error"] = max(
                metrics["maximum_variant_coordinate_error"], error
            )
            for key in (
                "atomic_numbers",
                "atom_names",
                "atom_to_residue",
                "formal_charge",
                "aromatic",
                "experimental_b_factor",
                "occupancy",
                "heavy_complete",
                "backbone_complete",
                "polymer_break_pairs",
                "ambiguous_disulfide_candidate_pairs",
                "suppressed_disulfide_candidate_pairs",
            ):
                require(
                    np.array_equal(value[key], graphs[role][key]), f"Changed static field: {key}"
                )
            _, variant_bonds = connectivity(value)
            require(variant_bonds == bonds[role], "Changed covalent topology")
            covalent = np.asarray(list(bonds[role]), dtype=np.int32).T
            old_lengths = np.linalg.norm(
                coordinates[role][covalent[0]] - coordinates[role][covalent[1]], axis=1
            )
            new_lengths = np.linalg.norm(xyz[covalent[0]] - xyz[covalent[1]], axis=1)
            require(
                np.max(np.abs(old_lengths - new_lengths), initial=0) < 1e-7,
                "Changed covalent geometry",
            )
            distances = np.linalg.norm(
                value["positions"][value["edge_index"][0]]
                - value["positions"][value["edge_index"][1]],
                axis=1,
            )
            require(
                np.max(np.abs(distances - value["edge_distance"]), initial=0) < 3e-4,
                "Stale edge distances",
            )
            output["spatial_distance_tie_pairs"] += spatial_policy(value, xyz, bonds[role])
            changed = dict(coordinates)
            changed[role] = xyz
            require(
                contact_pairs(
                    changed["antibody"],
                    changed["antigen"],
                    graphs["antibody"]["atom_to_residue"],
                    graphs["antigen"]["atom_to_residue"],
                )
                == native_pairs,
                "Changed complete observed residue contact matrix",
            )
            native = np.concatenate((coordinates["antibody"], coordinates["antigen"], context))
            proposed = np.concatenate((changed["antibody"], changed["antigen"], context))
            numbers = np.concatenate(
                (
                    graphs["antibody"]["atomic_numbers"],
                    graphs["antigen"]["atomic_numbers"],
                    context_elements,
                )
            )
            offset = 0 if role == "antibody" else len(coordinates["antibody"])
            peak, worsening = check_clashes(
                native,
                proposed,
                moved + offset,
                numbers,
                [adjacency["antibody"], adjacency["antigen"]],
                [0, len(coordinates["antibody"])],
            )
            metrics["maximum_existing_severe_overlap"] = max(
                metrics["maximum_existing_severe_overlap"], peak
            )
            metrics["maximum_existing_overlap_worsening"] = max(
                metrics["maximum_existing_overlap_worsening"], worsening
            )
            area = value["atom_sasa"]
            require(
                len(area) == len(xyz) and np.isfinite(area).all() and np.all(area >= 0),
                "Invalid atom SASA",
            )
            summed = np.bincount(
                value["atom_to_residue"], weights=area, minlength=len(mapping["residues"])
            ).astype(np.float32)
            require(np.array_equal(summed, value["residue_sasa"]), "SASA residue aggregation")
            require(np.array_equal(summed > 0, value["surface_mask"]), "SASA surface mask")
            if variant["example_id"] in sample_ids:
                params = freesasa.Parameters(
                    {
                        "algorithm": freesasa.ShrakeRupley,
                        "probe-radius": 1.4,
                        "n-points": 960,
                        "n-threads": 1,
                    }
                )
                calc = freesasa.calcCoord(
                    xyz.reshape(-1).tolist(),
                    [RADII[int(z)] for z in value["atomic_numbers"]],
                    params,
                )
                independent = np.asarray(
                    [calc.atomArea(i) for i in range(len(xyz))], dtype=np.float32
                )
                require(
                    np.max(np.abs(independent - area), initial=0) <= 1e-3,
                    "Independent SASA recomputation differs",
                )
                output["independent_sasa_recomputations"] += 1
            output["audited_views"] += 1
            output["changed_residues"] += len(residues)
            output["changed_atoms"] += len(moved)
        output["audited_parents"] += 1
        return {"counts": dict(output), "maxima": dict(metrics)}
    except Exception as error:
        return {"failure": {"parent_id": parent["example_id"], "error": str(error)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases/v0.1.0-draft"
    parent_path = release / "manifests/examples.jsonl"
    suffix = "-smoke" if args.smoke else ""
    manifest_path = release / f"manifests/augmentations{suffix}.jsonl"
    training_path = release / "sabdab2/splits/train.txt"
    generation_path = release / f"reports/augmentation-generation{suffix}.json"
    inventory_path = release / f"manifests/augmentation-shards{suffix}.json"
    run_path = release / f"provenance/augmentation-run{suffix}.json"
    generation = json.loads(generation_path.read_text())
    parents = {v["example_id"]: v for v in map(json.loads, parent_path.open())}
    training = set(training_path.read_text().splitlines())
    records = [json.loads(v) for v in manifest_path.open()]
    expected_parent_count = generation["eligible_training_parents"]
    require(
        len(records) == expected_parent_count * 2
        and len({r["example_id"] for r in records}) == len(records),
        "Incomplete or duplicated two-view membership",
    )
    by_parent = defaultdict(list)
    accepted = []
    for record in records:
        require(record["parent_id"] in parents, "Unknown augmentation parent")
        parent = parents[record["parent_id"]]
        require(
            parent["example_id"] in training and parent["split"] == record["split"] == "train",
            "Heldout lineage contamination",
        )
        by_parent[record["parent_id"]].append(record["variant_role"])
        require(record["status"] in ("complete", "excluded"), "Unknown generation status")
        if record["status"] == "complete":
            accepted.append(record)
    require(
        len(by_parent) == expected_parent_count
        and all(sorted(v) == ["antibody", "antigen"] for v in by_parent.values()),
        "Parent role coverage",
    )
    require(sha(manifest_path) == generation["manifest_sha256"], "Generation manifest pin")
    require(sha(parent_path) == generation["parent_manifest_sha256"], "Generation parent pin")
    require(len(accepted) > 0, "No accepted augmentation views")
    require(len(accepted) == generation["accepted_views"], "Generation accepted count mismatch")
    require(
        len(records) - len(accepted) == generation["excluded_views"], "Generation exclusion count"
    )
    run = json.loads(run_path.read_text())
    require(run["fingerprint"] == generation["fingerprint"], "Run/generation fingerprint")
    require(run["config"] == generation["config"], "Run/generation configuration")
    ordered_ids = [p["example_id"] for p in parents.values() if p["split"] == "train"]
    if args.smoke:
        ordered_ids = ordered_ids[:expected_parent_count]
    require(set(by_parent) == set(ordered_ids), "Wrong targeted training parents")
    fingerprint = hashlib.sha256(
        json.dumps(run["inputs"], sort_keys=True).encode()
        + json.dumps(run["config"], sort_keys=True).encode()
        + json.dumps(ordered_ids).encode()
    ).hexdigest()
    require(fingerprint == run["fingerprint"], "Independent generation fingerprint reconstruction")
    repository = Path(__file__).resolve().parents[4]
    for name, expected in run["inputs"]["code_sha256"].items():
        require(sha(repository / name) == expected, "Frozen builder dependency changed: " + name)
    for name, expected in run["inputs"]["ccd_sha256"].items():
        require(sha(root / "raw/chemistry/ccd" / name) == expected, "CCD definition changed")
    require(sha(repository / "uv.lock") == run["inputs"]["uv_lock_sha256"], "uv lock changed")
    raw = root / "raw/sabdab2/0.2.0"
    require(
        sha(raw / "splits.tar.gz") == run["inputs"]["source_archive_sha256"],
        "Source archive changed",
    )
    require(
        sha(raw / "extracted/splits_final/abag_split.csv") == run["inputs"]["source_csv_sha256"],
        "Source CSV changed",
    )
    for name, expected in run["inputs"]["split_sha256"].items():
        require(sha(release / f"sabdab2/splits/{name}.txt") == expected, "Frozen split changed")
    grouped = defaultdict(list)
    for record in accepted:
        grouped[record["parent_id"]].append(record)
    selected = sorted(grouped)
    if args.limit:
        selected = selected[: args.limit]
    sample_ids = set(
        sorted(
            (r["example_id"] for r in accepted),
            key=lambda name: hashlib.sha256(name.encode()).hexdigest(),
        )[:64]
    )
    tasks = [
        (parents[key], grouped[key], str(root), sample_ids, generation["config"])
        for key in selected
    ]
    counts = Counter()
    maxima = defaultdict(float)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(audit_parent, tasks, chunksize=1), 1):
            if "failure" in result:
                failures.append(result["failure"])
            else:
                counts.update(result["counts"])
                for key, value in result["maxima"].items():
                    maxima[key] = max(maxima[key], value)
            if index % 100 == 0:
                print(
                    json.dumps(
                        {
                            "parents": index,
                            "views": counts["audited_views"],
                            "failures": len(failures),
                        }
                    ),
                    flush=True,
                )
    require(sha(manifest_path) == generation["manifest_sha256"], "Manifest changed during audit")
    if not failures and not args.limit:
        require(counts["audited_views"] == len(accepted), "Incomplete full-view audit")
        require(
            counts["independent_sasa_recomputations"] == min(64, len(accepted)),
            "Incomplete independent SASA sample",
        )
    report = {
        "status": "failed" if failures else ("partial" if args.limit or args.smoke else "pass"),
        "generated_at": datetime.now(UTC).isoformat(),
        "scope": "native-centered train-only chi1 robustness views; no energy-ensemble claim",
        "counts": dict(counts),
        "maxima": dict(maxima),
        "failures": failures,
        "accepted_views": len(accepted),
        "excluded_views": len(records) - len(accepted),
        "augmentation_manifest_sha256": sha(manifest_path),
        "parent_manifest_sha256": sha(parent_path),
        "training_ids_sha256": sha(training_path),
        "generation_fingerprint": generation["fingerprint"],
        "artifact_sha256": {
            path.relative_to(release).as_posix(): sha(path)
            for path in (
                parent_path,
                manifest_path,
                training_path,
                generation_path,
                inventory_path,
                run_path,
            )
        },
        "auditor_implementation_sha256": sha(Path(__file__)),
        "limitations": [
            "Heavy-atom clash proxy is not MolProbity or free-energy scoring.",
            "Native experimental geometry may already contain clashes; only introduced/worsened "
            "severe pairs are rejected.",
            "Views are label-preserving training perturbations, not independent observations.",
            "This audit does not establish ML improvement or state-of-the-art results.",
        ],
    }
    name = (
        "augmentation-scientific-audit-smoke.json"
        if args.limit or args.smoke
        else "augmentation-scientific-audit.json"
    )
    (release / "reports" / name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
