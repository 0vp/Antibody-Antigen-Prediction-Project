"""Release dictionaries to dense NumPy feature blocks.

Featurization stays NumPy-only and framework independent so it can run inside
loader workers. The release contract is documented in
``src/data/packaging/templates/SCHEMA.md``; this module never invents values for
features a source does not measure. Optional features carry an explicit presence
mask, because an absent SASA field is not a measured zero.
"""

from __future__ import annotations

import numpy as np

# Supported heavy elements; anything else falls into the trailing "other" slot.
ELEMENTS: tuple[int, ...] = (6, 7, 8, 16, 15, 34)
ATOM_FEATURE_DIM = len(ELEMENTS) + 1 + 6
EDGE_FEATURE_DIM = 2 + 5 + 1 + 16
RESIDUE_FEATURE_DIM = 8

#: Column of the per-atom block holding normalised SASA, and the flag saying whether it
#: was measured. PDB-REDO pretraining graphs carry no SASA, so the flag is what keeps an
#: absent value distinct from a measured zero.
ATOM_SASA_INDEX = len(ELEMENTS) + 1 + 4
ATOM_SASA_PRESENT_INDEX = len(ELEMENTS) + 1 + 5
CDR_CLASSES = 7  # framework plus HCDR1-3 and LCDR1-3.

_RBF_CENTERS = np.linspace(0.0, 8.0, 16, dtype=np.float32)
_RBF_WIDTH = np.float32(_RBF_CENTERS[1] - _RBF_CENTERS[0])


def _one_hot(values: np.ndarray, classes: int) -> np.ndarray:
    out = np.zeros((len(values), classes), dtype=np.float32)
    valid = (values >= 0) & (values < classes)
    out[np.flatnonzero(valid), values[valid].astype(np.int64)] = 1.0
    return out


def rbf(distances: np.ndarray) -> np.ndarray:
    """Smooth radial basis expansion of interatomic distances."""
    delta = distances.astype(np.float32)[:, None] - _RBF_CENTERS[None, :]
    return np.exp(-((delta / _RBF_WIDTH) ** 2)).astype(np.float32)


def atom_features(graph: dict) -> np.ndarray:
    """Per-atom chemistry and experimental-uncertainty block, shape [N, ATOM_FEATURE_DIM].

    SASA is optional: PDB-REDO pretraining graphs do not carry it. The presence
    flag lets one encoder consume both sources without treating absence as zero.
    """
    numbers = np.asarray(graph["atomic_numbers"]).astype(np.int64)
    element = np.full(len(numbers), len(ELEMENTS), dtype=np.int64)
    for slot, atomic_number in enumerate(ELEMENTS):
        element[numbers == atomic_number] = slot
    blocks = [_one_hot(element, len(ELEMENTS) + 1)]

    charge = np.asarray(graph["formal_charge"], dtype=np.float32) / 2.0
    aromatic = np.asarray(graph["aromatic"], dtype=np.float32)
    b_factor = np.clip(np.asarray(graph["experimental_b_factor"], dtype=np.float32), 0.0, 100.0)
    occupancy = np.clip(np.asarray(graph["occupancy"], dtype=np.float32), 0.0, 1.0)
    if "atom_sasa" in graph:
        sasa = np.clip(np.asarray(graph["atom_sasa"], dtype=np.float32), 0.0, 100.0) / 50.0
        has_sasa = np.ones(len(numbers), dtype=np.float32)
    else:
        sasa = np.zeros(len(numbers), dtype=np.float32)
        has_sasa = np.zeros(len(numbers), dtype=np.float32)
    blocks.append(np.stack([charge, aromatic, b_factor / 100.0, occupancy, sasa, has_sasa], axis=1))
    return np.concatenate(blocks, axis=1).astype(np.float32)


def edge_features(graph: dict) -> np.ndarray:
    """Per-edge relation, provenance, bond order and distance block."""
    edge_type = np.asarray(graph["edge_type"], dtype=np.int64)
    origin = np.asarray(graph["edge_origin"], dtype=np.int64)
    order = np.asarray(graph["bond_order"], dtype=np.float32)[:, None] / 3.0
    distance = rbf(np.asarray(graph["edge_distance"], dtype=np.float32))
    return np.concatenate(
        [_one_hot(edge_type, 2), _one_hot(origin, 5), order, distance], axis=1
    ).astype(np.float32)


def residue_features(graph: dict, residue_count: int) -> np.ndarray:
    """Per-residue completeness and accessibility block, shape [R, RESIDUE_FEATURE_DIM].

    Completeness flags matter downstream: an incomplete residue can hide a
    contact, so the head is allowed to see that uncertainty.
    """
    heavy = np.asarray(graph["heavy_complete"], dtype=np.float32)
    backbone = np.asarray(graph["backbone_complete"], dtype=np.float32)
    if "residue_sasa" in graph:
        sasa = np.clip(np.asarray(graph["residue_sasa"], dtype=np.float32), 0.0, 300.0) / 150.0
        surface = np.asarray(graph["surface_mask"], dtype=np.float32)
        present = np.ones(residue_count, dtype=np.float32)
    else:
        sasa = np.zeros(residue_count, dtype=np.float32)
        surface = np.zeros(residue_count, dtype=np.float32)
        present = np.zeros(residue_count, dtype=np.float32)

    counts = np.bincount(
        np.asarray(graph["atom_to_residue"], dtype=np.int64), minlength=residue_count
    ).astype(np.float32)
    positions = np.asarray(graph["positions"], dtype=np.float32)
    centroid = np.zeros((residue_count, 3), dtype=np.float32)
    np.add.at(centroid, np.asarray(graph["atom_to_residue"], dtype=np.int64), positions)
    centroid /= np.maximum(counts, 1.0)[:, None]
    # Depth proxy: distance from the partner's own centroid, in its exported frame.
    radius = np.linalg.norm(centroid - centroid.mean(axis=0, keepdims=True), axis=1)

    return np.stack(
        [
            heavy,
            backbone,
            sasa,
            surface,
            present,
            counts / 10.0,
            radius / 25.0,
            np.log1p(counts),
        ],
        axis=1,
    ).astype(np.float32)


def cdr_features(cdr: dict | None, residue_count: int) -> np.ndarray:
    """Antibody CDR block; unknown mapping stays distinct from framework."""
    out = np.zeros((residue_count, CDR_CLASSES + 1), dtype=np.float32)
    if cdr is None:
        return out
    region = np.asarray(cdr["cdr_region"], dtype=np.int64)
    known = np.asarray(cdr["cdr_mapping_known"], dtype=bool)
    rows = np.flatnonzero(known & (region >= 0) & (region < CDR_CLASSES))
    out[rows, region[rows]] = 1.0
    out[:, CDR_CLASSES] = known.astype(np.float32)
    return out


def sequence_rows(metadata: dict) -> tuple[list[str], np.ndarray]:
    """Per-residue chain id and full-sequence position for language-model joins.

    Residue rows are resolved residues only; the sequence index is the position
    in the expected full chain sequence, never the graph row or author number.
    """
    chains = [residue["chain_id"] for residue in metadata["residues"]]
    index = np.asarray(
        [residue["sequence_index"] for residue in metadata["residues"]], dtype=np.int64
    )
    return chains, index


def chain_sequence_ids(metadata: dict) -> dict[str, str]:
    """Label chain id to full-sequence SHA-256, preferring the canonical hashes."""
    hashes = dict(metadata.get("sequence_hashes") or {})
    for chain_id, chain in metadata["chains"].items():
        hashes.setdefault(chain_id, chain.get("sequence_id"))
    return {key: value for key, value in hashes.items() if value}
