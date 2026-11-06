"""Template covalent connectivity and distinct distance-neighbor relations."""

import numpy as np
from scipy.spatial import cKDTree


def construct_graph(
    partner: dict, templates: dict, radius: float = 5.0, max_neighbors: int = 32
) -> dict:
    xyz = partner["positions"]
    mapping = partner["atom_to_residue"]
    names = partner["atom_names"]
    atoms = [{} for _ in partner["residues"]]
    for i, (r, n) in enumerate(zip(mapping, names, strict=True)):
        atoms[r][str(n)] = i
    bonds = {}
    bond_warnings = []
    polymer_breaks = []
    orders = {"SING": 1, "DOUB": 2, "TRIP": 3, "AROM": 1.5}

    def bond(i, j, order, origin=0):
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        if not 0.65 < d < 2.6:
            bond_warnings.append({"atoms": [int(i), int(j)], "distance": d})
        bonds[tuple(sorted((i, j)))] = (order, origin)

    for r, meta in enumerate(partner["residues"]):
        for a, b, o in templates[meta["name"]]["bonds"]:
            if a in atoms[r] and b in atoms[r]:
                bond(atoms[r][a], atoms[r][b], orders[o])
    for r in range(len(atoms) - 1):
        a, b = partner["residues"][r : r + 2]
        if (
            a["chain_id"] == b["chain_id"]
            and b["label_seq_id"] == a["label_seq_id"] + 1
            and "C" in atoms[r]
            and "N" in atoms[r + 1]
        ):
            i, j = atoms[r]["C"], atoms[r + 1]["N"]
            if np.linalg.norm(xyz[i] - xyz[j]) < 1.9:
                bond(i, j, 1, 1)
            else:
                polymer_breaks.append([i, j])
    for i, j, _ in partner.get("explicit_links", []):
        bond(i, j, 1, 2)
    sulphur = [
        a["SG"]
        for a, m in zip(atoms, partner["residues"], strict=True)
        if m["name"] == "CYS" and "SG" in a
    ]
    # Distance alone cannot choose a chemically valid assignment in a crowded SG cluster.
    # Source annotations take priority, and inference requires an isolated two-SG component.
    explicit_sg_neighbors = {}
    sg = set(sulphur)
    for (i, j), (_, origin) in bonds.items():
        if origin == 2 and mapping[i] != mapping[j]:
            if i in sg:
                explicit_sg_neighbors.setdefault(i, set()).add(j)
            if j in sg:
                explicit_sg_neighbors.setdefault(j, set()).add(i)
    if any(len(neighbors) > 1 for neighbors in explicit_sg_neighbors.values()):
        raise ValueError("Conflicting explicit covalent partners for one cysteine SG")
    occupied_sg = set(explicit_sg_neighbors)
    candidates = set()
    suppressed = []
    if len(sulphur) > 1:
        for a, b in cKDTree(xyz[sulphur]).query_pairs(2.3):
            i, j = sorted((sulphur[a], sulphur[b]))
            if (i, j) in bonds:
                continue
            if i in occupied_sg or j in occupied_sg:
                suppressed.append((i, j))
            else:
                candidates.add((i, j))
    adjacency = {}
    for i, j in candidates:
        adjacency.setdefault(i, set()).add(j)
        adjacency.setdefault(j, set()).add(i)
    visited = set()
    ambiguous = []
    for start in sorted(adjacency):
        if start in visited:
            continue
        component = set()
        pending = [start]
        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            pending.extend(adjacency[node] - component)
        visited.update(component)
        if len(component) == 2:
            i, j = sorted(component)
            bond(i, j, 1, 3)
        else:
            ambiguous.extend(pair for pair in candidates if pair[0] in component)
    if bond_warnings:
        raise ValueError(f"Implausible template bond geometry: {bond_warnings[:3]}")
    edges = []
    types = []
    bo = []
    origins = []
    for (i, j), (o, origin) in sorted(bonds.items()):
        edges.extend([(i, j), (j, i)])
        types.extend([0, 0])
        bo.extend([o, o])
        origins.extend([origin, origin])
    # Symmetric union of per-node nearest nonbonded lists. Preserve all covalent edges.
    tree = cKDTree(xyz)
    n_atoms = len(xyz)
    covalent_degree = np.zeros(n_atoms, dtype=np.int32)
    for i, j in bonds:
        covalent_degree[i] += 1
        covalent_degree[j] += 1
    k = min(n_atoms, max_neighbors + 1 + int(covalent_degree.max(initial=0)))
    distances, neighbors = tree.query(
        xyz, k=k, distance_upper_bound=np.nextafter(radius, np.inf), workers=1
    )
    if k == 1:
        distances, neighbors = distances[:, None], neighbors[:, None]
    ranking = np.lexsort((neighbors, distances), axis=1)
    neighbors = np.take_along_axis(neighbors, ranking, axis=1)
    distances = np.take_along_axis(distances, ranking, axis=1)
    sources = np.broadcast_to(np.arange(n_atoms)[:, None], neighbors.shape)
    eligible = (neighbors < n_atoms) & (neighbors != sources) & (distances <= radius)
    encoded = np.minimum(sources, neighbors) * n_atoms + np.maximum(sources, neighbors)
    bond_codes = np.asarray([i * n_atoms + j for i, j in bonds], dtype=np.int64)
    eligible &= ~np.isin(encoded, bond_codes)
    selected = eligible & (np.cumsum(eligible, axis=1) <= max_neighbors)
    spatial = set(
        map(
            tuple,
            np.unique(
                np.sort(np.column_stack((sources[selected], neighbors[selected])), axis=1), axis=0
            ),
        )
    )
    all_counts = tree.query_ball_point(xyz, radius, return_length=True) - 1 - covalent_degree
    truncated = int(np.maximum(all_counts - max_neighbors, 0).sum())
    for i, j in sorted(spatial):
        edges.extend([(i, j), (j, i)])
        types.extend([1, 1])
        bo.extend([0, 0])
        origins.extend([4, 4])
    ei = np.asarray(edges, dtype=np.int32).T if edges else np.empty((2, 0), dtype=np.int32)
    centered = xyz - xyz.mean(axis=0)
    return {
        "positions": centered.astype(np.float32),
        "atomic_numbers": partner["atomic_numbers"],
        "atom_names": names,
        "atom_to_residue": mapping,
        "formal_charge": partner["formal_charge"],
        "aromatic": partner["aromatic"],
        "experimental_b_factor": partner["experimental_b_factor"],
        "occupancy": partner["occupancy"],
        "polymer_break_pairs": np.asarray(polymer_breaks, dtype=np.int32).reshape(-1, 2).T,
        "ambiguous_disulfide_candidate_pairs": np.asarray(sorted(ambiguous), dtype=np.int32)
        .reshape(-1, 2)
        .T,
        "suppressed_disulfide_candidate_pairs": np.asarray(sorted(suppressed), dtype=np.int32)
        .reshape(-1, 2)
        .T,
        "edge_index": ei,
        "edge_type": np.asarray(types, dtype=np.int8),
        "bond_order": np.asarray(bo, dtype=np.float32),
        "edge_origin": np.asarray(origins, dtype=np.int8),
        "edge_distance": np.linalg.norm(xyz[ei[0]] - xyz[ei[1]], axis=1).astype(np.float32),
        "heavy_complete": np.asarray([r["heavy_complete"] for r in partner["residues"]]),
        "backbone_complete": np.asarray([r["backbone_complete"] for r in partner["residues"]]),
        "truncated_directed_neighbors": np.array(truncated, dtype=np.int64),
    }
