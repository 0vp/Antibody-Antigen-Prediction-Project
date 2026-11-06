"""Native-centered chi1 perturbations and relative heavy-atom clash guards.

These are bounded robustness views, not a rotamer-library sampler, energy minimum,
MD ensemble, or MolProbity all-atom clashscore. Original atoms remain unchanged in
identity; rotations are proper rigid transforms of complete distal sidechains.
"""

from collections import defaultdict

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from data.preprocessing.annotations.accessibility import RADII
from data.preprocessing.structures.chemistry import column

EXCLUDED = {"ALA", "GLY", "PRO", "CYS", "MSE", "SEC", "PYL"}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
NONMETALS = {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 52, 53, 54}


class UnsafeAugmentationContext(ValueError):
    """A native observation remains valid but cannot safely support this augmentation."""


def context_number(value):
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise UnsafeAugmentationContext("Invalid source-environment numeric field") from error
    if not np.isfinite(result):
        raise UnsafeAugmentationContext("Nonfinite source-environment numeric field")
    return result


def covalent_adjacency(graph):
    result = [set() for _ in graph["positions"]]
    edges = graph["edge_index"][:, graph["edge_type"] == 0]
    for i, j in edges.T:
        result[int(i)].add(int(j))
    return result


def rotation_about_axis(points, origin, axis, angle_degrees):
    """Rodrigues proper rotation; no bond lengths or attached ring geometry change."""
    axis = np.asarray(axis, dtype=np.float64)
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Degenerate chi1 axis")
    axis = axis / length
    theta = np.deg2rad(angle_degrees)
    relative = points - origin
    return origin + (
        relative * np.cos(theta)
        + np.cross(axis, relative) * np.sin(theta)
        + np.outer(relative @ axis, axis) * (1 - np.cos(theta))
    )


def source_environment(block, partners):
    """Select coherent first-model source heavy atoms outside represented partners."""
    fields = [
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_seq_id",
        "auth_seq_id",
        "pdbx_PDB_ins_code",
        "pdbx_PDB_model_num",
        "occupancy",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    ]
    values = {key: column(block, "_atom_site." + key) for key in fields}
    selected = set()
    for partner in partners:
        for atom, residue in zip(partner["atom_names"], partner["atom_to_residue"], strict=True):
            meta = partner["residues"][int(residue)]
            selected.add((meta["chain_id"], str(meta["label_seq_id"]), str(atom)))
    groups = defaultdict(list)
    first_model = values["pdbx_PDB_model_num"][0]
    for index, symbol in enumerate(values["type_symbol"]):
        if (
            symbol.upper() in ("H", "D")
            or values["pdbx_PDB_model_num"][index] != first_model
            or context_number(values["occupancy"][index]) <= 0
        ):
            continue
        group = tuple(
            values[key][index]
            for key in ("label_asym_id", "label_seq_id", "auth_seq_id", "pdbx_PDB_ins_code")
        )
        groups[group].append(index)
    xyz, elements = [], []
    for indices in groups.values():
        if len({values["label_comp_id"][i] for i in indices}) != 1:
            raise UnsafeAugmentationContext("Ambiguous source-environment residue identity")
        alternatives = sorted({values["label_alt_id"][i] for i in indices} - {".", "?"})
        chosen = (
            min(
                alternatives,
                key=lambda alt: (
                    -sum(
                        float(values["occupancy"][i])
                        for i in indices
                        if values["label_alt_id"][i] == alt
                    ),
                    alt,
                ),
            )
            if alternatives
            else "."
        )
        kept = [i for i in indices if values["label_alt_id"][i] in (".", "?", chosen)]
        names = [values["label_atom_id"][i] for i in kept]
        if len(names) != len(set(names)):
            raise UnsafeAugmentationContext("Duplicate selected source-environment atom names")
        for i in kept:
            key = tuple(
                values[field][i] for field in ("label_asym_id", "label_seq_id", "label_atom_id")
            )
            if key in selected:
                continue
            element = gemmi.Element(values["type_symbol"][i])
            if element.atomic_number <= 1 or element.vdw_r <= 0:
                raise UnsafeAugmentationContext("Unsupported source-environment element")
            xyz.append(
                [context_number(values[field][i]) for field in ("Cartn_x", "Cartn_y", "Cartn_z")]
            )
            elements.append(element.atomic_number)
    protected = set()
    for link_index, kind in enumerate(column(block, "_struct_conn.conn_type_id")):
        if not (kind.startswith("covale") or kind in ("disulf", "metalc")):
            continue
        endpoints = []
        for side in (1, 2):
            chain = column(block, f"_struct_conn.ptnr{side}_label_asym_id")
            position = column(block, f"_struct_conn.ptnr{side}_label_seq_id")
            if (
                chain
                and position
                and chain[link_index] not in (".", "?", "")
                and position[link_index] not in (".", "?", "")
            ):
                endpoints.append((chain[link_index], position[link_index]))
        # Conservatively protect every known endpoint, including symmetry/partial links.
        protected.update(endpoints)
    coordinates = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(coordinates).all():
        raise UnsafeAugmentationContext("Nonfinite source-environment coordinates")
    return coordinates, np.asarray(elements, dtype=np.int16), protected


def atomic_radii(elements):
    result = np.asarray(
        [RADII.get(int(number), float(gemmi.Element(int(number)).vdw_r)) for number in elements],
        dtype=np.float64,
    )
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise UnsafeAugmentationContext("Unsupported van der Waals radius")
    return result


def eligible_chi1(
    partner,
    graph,
    environment,
    environment_elements,
    protected,
    covalent_contact_guard=1.9,
    metal_coordination_guard=3.0,
):
    adjacency = covalent_adjacency(graph)
    atoms = defaultdict(dict)
    for i, (residue, name) in enumerate(
        zip(partner["atom_to_residue"], partner["atom_names"], strict=True)
    ):
        atoms[int(residue)][str(name)] = i
    environment_tree = cKDTree(environment) if len(environment) else None
    same_partner_tree = cKDTree(partner["positions"])
    metal_xyz = environment[[int(z) not in NONMETALS for z in environment_elements]]
    metal_tree = cKDTree(metal_xyz) if len(metal_xyz) else None
    candidates = []
    for rid, meta in enumerate(partner["residues"]):
        if (
            meta["name"] in EXCLUDED
            or not meta["heavy_complete"]
            or (meta["chain_id"], str(meta["label_seq_id"])) in protected
            or not {"CA", "CB", "N", "C", "O"}.issubset(atoms[rid])
        ):
            continue
        ca, cb = atoms[rid]["CA"], atoms[rid]["CB"]
        if cb not in adjacency[ca]:
            continue
        component, todo = set(), [cb]
        while todo:
            node = todo.pop()
            if node in component:
                continue
            component.add(node)
            todo.extend(j for j in adjacency[node] if {node, j} != {ca, cb} and j not in component)
        if ca in component or any(int(partner["atom_to_residue"][i]) != rid for i in component):
            continue
        moved = sorted(component - {cb})
        if not moved or any(str(partner["atom_names"][i]) in BACKBONE for i in moved):
            continue
        positions = partner["positions"][moved]
        if any(
            any(int(partner["atom_to_residue"][j]) != rid for j in neighbors)
            for neighbors in same_partner_tree.query_ball_point(positions, covalent_contact_guard)
        ):
            continue
        if environment_tree is not None and any(
            environment_tree.query_ball_point(positions, covalent_contact_guard)
        ):
            continue
        if metal_tree is not None and any(
            metal_tree.query_ball_point(positions, metal_coordination_guard)
        ):
            continue
        candidates.append({"residue_index": rid, "axis": [ca, cb], "moved_atoms": moved})
    return candidates, adjacency


def local_topology_exclusions(adjacency, offset=0):
    result = {}
    for atom, neighbors in enumerate(adjacency):
        ignored = {atom, *neighbors}
        for neighbor in neighbors:
            ignored.update(adjacency[neighbor])
        result[atom + offset] = {other + offset for other in ignored}
    return result


def clash_delta(
    native, proposed, moved, radii, topology, overlap_limit=0.4, worsening_tolerance=0.02
):
    """Pairwise rejection proxy, accounting for original clashes instead of counts alone."""
    tree = cKDTree(proposed)
    largest = float(radii.max())
    checked = set()
    maximum_overlap = maximum_worsening = 0.0
    for i in moved:
        near = tree.query_ball_point(proposed[i], float(radii[i] + largest - overlap_limit + 1e-6))
        for j in near:
            pair = tuple(sorted((int(i), int(j))))
            if pair in checked or j in topology.get(int(i), {int(i)}):
                continue
            checked.add(pair)
            overlap = float(radii[i] + radii[j] - np.linalg.norm(proposed[i] - proposed[j]))
            if overlap <= overlap_limit + 1e-8:
                continue
            before = float(radii[i] + radii[j] - np.linalg.norm(native[i] - native[j]))
            maximum_overlap = max(maximum_overlap, overlap)
            maximum_worsening = max(maximum_worsening, overlap - before)
            if before <= overlap_limit or overlap > before + worsening_tolerance:
                return False, {
                    "maximum_severe_overlap": maximum_overlap,
                    "maximum_worsening": maximum_worsening,
                }
    return True, {"maximum_severe_overlap": maximum_overlap, "maximum_worsening": maximum_worsening}
