"""Per-point physicochemical features: hydropathy and hydrogen-bond potential.

These are the two reconstruction targets of objective B's chemistry term. Both are
derived from the atom that generated the surface point, exactly as MaSIF and SurfBind
define them:

* hydropathy, the Kyte-Doolittle value of the nearest atom's residue, rescaled from
  its native ``[-4.5, 4.5]`` to ``[-1, 1]``;
* hydrogen-bond potential, a signed Gaussian in the angle between the polar atom's
  free direction and the surface point, ``+1`` toward an ideal donor and ``-1`` toward
  an ideal acceptor.

Because the release contains no hydrogens, a polar atom's free direction - where its
hydrogen or lone pair sits - is inferred as the direction pointing away from the mean of
its covalent neighbours.

Known simplification: nitrogen is classified as a donor and oxygen as an acceptor, which
is what the design specification prescribes. Hydroxyls (SER OG, THR OG1, TYR OH) are in
reality both, and a deprotonated histidine nitrogen can accept; those cases are scored by
element alone.
"""

import warnings

import numpy as np
from numpy.typing import NDArray

from pretrain.config import COVALENT_EDGE, SurfaceConfig
from pretrain.data.graph import AtomicGraph
from pretrain.surface.generate import Surface

#: Kyte & Doolittle (1982) hydropathy, in the original [-4.5, 4.5] scale.
#: SEC (U) is scored as cysteine and PYL (O) as lysine, their chemical analogues; MSE is
#: already reported as methionine by the release's parser.
KYTE_DOOLITTLE = {
    "A": 1.8,
    "R": -4.5,
    "N": -3.5,
    "D": -3.5,
    "C": 2.5,
    "Q": -3.5,
    "E": -3.5,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "L": 3.8,
    "K": -3.9,
    "M": 1.9,
    "F": 2.8,
    "P": -1.6,
    "S": -0.8,
    "T": -0.7,
    "W": -0.9,
    "Y": -1.3,
    "V": 4.2,
    "U": 2.5,
    "O": -3.9,
}

#: Largest magnitude of the native scale, used to normalise into [-1, 1].
HYDROPATHY_SCALE = 4.5

#: Hydrogen-bond sign by element: nitrogen donates, oxygen accepts, the rest are apolar.
HBOND_SIGN = {7: 1.0, 8: -1.0}

#: Number of chemistry channels produced per point: (hydropathy, hydrogen bond).
CHEMISTRY_CHANNELS = 2


def residue_hydropathy(one_letter: tuple[str, ...]) -> NDArray[np.float64]:
    """Map residue codes to normalised hydropathy.

    Input: ``[R]`` one-letter codes. Output: ``[R]`` values in ``[-1, 1]``. Raises
    ``ValueError`` for a code with no tabulated value rather than scoring it zero, which
    would silently claim neutrality.
    """
    unknown = sorted(set(one_letter) - set(KYTE_DOOLITTLE))
    if unknown:
        raise ValueError(f"No Kyte-Doolittle value for residue codes {unknown}")
    return np.array([KYTE_DOOLITTLE[code] for code in one_letter]) / HYDROPATHY_SCALE


def covalent_free_directions(graph: AtomicGraph) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Infer each atom's outward free direction from its covalent neighbours.

    Input: a validated graph. Output: ``([N, 3])`` unit vectors and ``([N])`` validity
    flags. The direction points from the mean of an atom's covalent neighbours toward the
    atom, which approximates where its hydrogen or lone pair projects. Atoms with no
    covalent neighbour, or whose neighbours average onto the atom itself, are marked
    invalid instead of receiving an arbitrary direction.
    """
    covalent = graph.edge_index[:, graph.edge_type == COVALENT_EDGE]
    totals = np.zeros((graph.n_atoms, 3), dtype=np.float64)
    counts = np.zeros(graph.n_atoms, dtype=np.int64)
    if covalent.shape[1]:
        np.add.at(totals, covalent[0], graph.positions[covalent[1]])
        np.add.at(counts, covalent[0], 1)
    valid = counts > 0
    directions = np.zeros((graph.n_atoms, 3), dtype=np.float64)
    if valid.any():
        centroid = totals[valid] / counts[valid, None]
        offset = graph.positions[valid] - centroid
        lengths = np.linalg.norm(offset, axis=1)
        usable = lengths > 1.0e-6
        rows = np.flatnonzero(valid)[usable]
        directions[rows] = offset[usable] / lengths[usable, None]
        valid[np.flatnonzero(valid)[~usable]] = False
    return directions, valid


def point_chemistry(
    graph: AtomicGraph, surface: Surface, config: SurfaceConfig
) -> NDArray[np.float32]:
    """Compute the per-point chemistry targets.

    Input: a validated graph, its surface, and the surface configuration. Output:
    ``[P, 2]`` float32 whose columns are normalised hydropathy and hydrogen-bond
    potential, both within ``[-1, 1]``.

    Raises ``ValueError`` if the surface does not belong to this graph.
    """
    if surface.point_to_atom.size and int(surface.point_to_atom.max()) >= graph.n_atoms:
        raise ValueError("surface point_to_atom indexes an atom outside the graph")

    nearest = surface.point_to_atom.astype(np.int64)
    hydropathy = residue_hydropathy(graph.residue_one_letter)
    residue_of_point = graph.atom_to_residue[nearest].astype(np.int64)

    signs = np.zeros(graph.n_atoms, dtype=np.float64)
    for number, sign in HBOND_SIGN.items():
        signs[graph.atomic_numbers == number] = sign

    directions, valid = covalent_free_directions(graph)
    polar_without_direction = int(np.count_nonzero((signs != 0.0) & ~valid))
    if polar_without_direction:
        warnings.warn(
            f"{graph.chain_id}: {polar_without_direction} polar atoms have no covalent "
            "neighbour; their hydrogen-bond potential is reported as zero",
            stacklevel=2,
        )

    offsets = surface.points.astype(np.float64) - graph.positions[nearest]
    lengths = np.linalg.norm(offsets, axis=1)
    measurable = (lengths > 1.0e-9) & valid[nearest] & (signs[nearest] != 0.0)
    cosine = np.zeros(len(offsets), dtype=np.float64)
    cosine[measurable] = np.einsum(
        "pk,pk->p", offsets[measurable] / lengths[measurable, None], directions[nearest][measurable]
    )
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    gamma = np.deg2rad(config.hbond_sigma_degrees)
    hbond = np.where(measurable, signs[nearest] * np.exp(-(angle**2) / (2.0 * gamma**2)), 0.0)

    features = np.stack([hydropathy[residue_of_point], hbond], axis=1)
    if not np.isfinite(features).all():
        raise ValueError(f"{graph.chain_id}: chemistry produced non-finite values")
    if np.abs(features).max() > 1.0 + 1.0e-9:
        raise ValueError(f"{graph.chain_id}: chemistry escaped the [-1, 1] range")
    return features.astype(np.float32)
