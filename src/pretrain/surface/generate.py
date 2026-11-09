"""Atoms to an oriented surface point cloud, via a smooth signed-distance level set.

The surface is the level set ``Phi(x) = probe_radius + level`` of

    Phi(x) = -sigma * log sum_i exp( -( ||x - x_i|| - r_i ) / sigma ),

a smooth minimum of the distance to each atom's van der Waals sphere. For a lone atom
this reduces exactly to ``Phi(x) = ||x - x_i|| - r_i``, so the level set is the sphere of
radius ``r_i + probe_radius + level``: the solvent-accessible surface.

This subtraction of ``r_i`` is a deliberate correction to the design specification, whose
formula omits the radii and therefore places a lone atom's ``level = 0`` isosurface at
the atom centre rather than on the sphere its own oracle test requires. See
``docs/research/pretrain_deviations.md``.

Known limitation: the level set includes fully buried internal cavities. These points are
geometrically on the surface but not solvent-reachable. No flood fill is applied, so the
cloud is the offset surface, not a solvent-reachability-filtered one.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from pretrain.config import SurfaceConfig

#: Bondi van der Waals radii in Angstrom, keyed by atomic number. The release's parser
#: accepts the 20 standard residues plus SEC, PYL and MSE, so only these elements occur.
VDW_RADII = {
    6: 1.70,  # C
    7: 1.55,  # N
    8: 1.52,  # O
    16: 1.80,  # S
    34: 1.90,  # Se
}


@dataclass(frozen=True)
class Surface:
    """An oriented surface point cloud with per-point curvature and atom attribution.

    All arrays have length ``n_points``. ``points`` are Angstrom in the same frame as the
    graph's ``positions``. ``normals`` are unit vectors pointing away from the molecule.
    """

    points: NDArray[np.float32]
    normals: NDArray[np.float32]
    curvature: NDArray[np.float32]
    point_to_atom: NDArray[np.int32]

    @property
    def n_points(self) -> int:
        """Number of surviving surface points."""
        return int(self.points.shape[0])

    def validate(self) -> None:
        """Prove the shape, finiteness and unit-normal agreements consumers rely on."""
        p = self.n_points
        if p == 0:
            raise ValueError("surface has no points")
        if self.points.shape != (p, 3) or self.normals.shape != (p, 3):
            raise ValueError("points and normals must both be [P, 3]")
        if self.curvature.shape != (p,) or self.point_to_atom.shape != (p,):
            raise ValueError("curvature and point_to_atom must both be [P]")
        for name in ("points", "normals", "curvature"):
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} contains non-finite values")
        lengths = np.linalg.norm(self.normals, axis=1)
        if not np.allclose(lengths, 1.0, atol=1.0e-4):
            raise ValueError("normals must be unit vectors")
        if np.any(self.point_to_atom < 0):
            raise ValueError("point_to_atom must be non-negative")


def atom_radii(atomic_numbers: NDArray[np.int16]) -> NDArray[np.float64]:
    """Map atomic numbers to van der Waals radii.

    Input: ``[N]`` atomic numbers. Output: ``[N]`` radii in Angstrom. Raises
    ``ValueError`` for any element outside the release's supported set rather than
    substituting a default radius.
    """
    unknown = sorted(set(np.unique(atomic_numbers).tolist()) - set(VDW_RADII))
    if unknown:
        raise ValueError(f"No van der Waals radius for atomic numbers {unknown}")
    table = np.zeros(max(VDW_RADII) + 1, dtype=np.float64)
    for number, radius in VDW_RADII.items():
        table[number] = radius
    return table[atomic_numbers]


def signed_distance(
    points: NDArray[np.float64],
    atoms: NDArray[np.float64],
    radii: NDArray[np.float64],
    sigma: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate the smooth signed distance and its gradient at every query point.

    Input: ``[P, 3]`` query points, ``[N, 3]`` atom centres, ``[N]`` radii, bandwidth
    ``sigma``. Output: ``([P], [P, 3])`` values and gradients. The value is computed by
    a shifted log-sum-exp, so it is exact to floating point for any ``sigma`` and never
    overflows; the gradient is the convex combination ``sum_i w_i (x - x_i)/||x - x_i||``
    of unit vectors, hence has norm at most one.
    """
    offsets = points[:, None, :] - atoms[None, :, :]
    # einsum squares and reduces in one pass; np.linalg.norm would first materialise a
    # second [P, N, 3] array, which dominated the profile.
    distances = np.sqrt(np.einsum("pnk,pnk->pn", offsets, offsets))
    # A query point exactly on an atom centre has an undefined direction; nudge it off.
    np.maximum(distances, 1.0e-12, out=distances)
    surface_gap = distances - radii[None, :]
    smallest = surface_gap.min(axis=1, keepdims=True)
    weights = np.exp(-(surface_gap - smallest) / sigma)
    total = weights.sum(axis=1, keepdims=True)
    value = smallest[:, 0] - sigma * np.log(total[:, 0])
    # Fold the 1/distance of each unit direction into the weight, so the gradient needs
    # no second [P, N, 3] temporary. The result is the same convex combination.
    weights /= total * distances
    gradient = np.einsum("pn,pnk->pk", weights, offsets)
    return value, gradient


def _evaluate_in_chunks(
    points: NDArray[np.float64],
    atoms: NDArray[np.float64],
    radii: NDArray[np.float64],
    config: SurfaceConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply ``signed_distance`` in bounded, spatially restricted slices.

    Two bounded approximations make whole-corpus generation tractable, and both are
    measured rather than assumed (see ``tests/test_pretrain_surface.py``):

    * points are processed in slices of ``point_batch``, so peak memory is independent
      of ``P``;
    * each slice only sees atoms within ``sdf_cutoff`` of its bounding box. Because the
      summand of an omitted atom is at most ``exp(-(sdf_cutoff - r_max)/sigma)`` relative
      to the nearest atom's, the omitted mass is negligible; the test asserts the
      resulting displacement against an exact evaluation.
    """
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    reach = config.sdf_cutoff
    for start in range(0, len(points), config.point_batch):
        stop = min(start + config.point_batch, len(points))
        chunk = points[start:stop]
        lower = chunk.min(axis=0) - reach
        upper = chunk.max(axis=0) + reach
        nearby = np.flatnonzero(((atoms >= lower) & (atoms <= upper)).all(axis=1))
        if nearby.size == 0:
            raise ValueError("a surface chunk has no atom within sdf_cutoff")
        values[start:stop], gradients[start:stop] = signed_distance(
            chunk, atoms[nearby], radii[nearby], config.sdf_sigma
        )
    return values, gradients


def _sample_candidates(
    atoms: NDArray[np.float64],
    radii: NDArray[np.float64],
    config: SurfaceConfig,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Seed ``points_per_atom`` candidates on each atom's own offset sphere.

    Starting on the exact level set of the isolated atom means projection only has to
    correct for neighbouring atoms, which converges in a few steps.
    """
    n = len(atoms)
    directions = rng.normal(size=(n, config.points_per_atom, 3))
    directions /= np.linalg.norm(directions, axis=2, keepdims=True)
    offsets = (radii + config.target_level)[:, None, None] * directions
    return (atoms[:, None, :] + offsets).reshape(-1, 3)


def _order_by_locality(candidates: NDArray[np.float64]) -> NDArray[np.float64]:
    """Sort candidates along a Z-order curve so each chunk is spatially compact.

    Input and output are ``[P, 3]`` arrays holding the same points. Compact chunks make
    the bounding-box atom restriction in ``_evaluate_in_chunks`` tight, which is what
    makes generation affordable. The sort is deterministic.
    """
    from pretrain.surface.patches import morton_code

    return candidates[np.argsort(morton_code(candidates), kind="stable")]


def _project(
    candidates: NDArray[np.float64],
    atoms: NDArray[np.float64],
    radii: NDArray[np.float64],
    config: SurfaceConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Drive candidates onto the level set by damped Newton steps along the gradient.

    Output: ``(points, values, gradients)`` after the final step, so the caller can judge
    convergence from the same evaluation it will take normals from.
    """
    points = candidates.copy()
    target = config.target_level
    values = np.full(len(points), np.inf)
    gradients = np.zeros_like(points)
    active = np.arange(len(points))
    for _ in range(config.project_steps):
        if active.size == 0:
            break
        batch_values, batch_gradients = _evaluate_in_chunks(points[active], atoms, radii, config)
        values[active] = batch_values
        gradients[active] = batch_gradients
        residual = batch_values - target
        # Converged points keep the value and gradient recorded above and stop costing
        # anything; only the stragglers are evaluated again next round.
        moving = np.abs(residual) > config.project_tolerance
        if not moving.any():
            break
        rows = active[moving]
        step = residual[moving]
        direction = batch_gradients[moving]
        squared = np.einsum("pk,pk->p", direction, direction)
        # Where the gradient vanishes the step is undefined; leave those points to be
        # rejected by the convergence filter rather than moving them arbitrarily.
        scale = np.where(squared > 1.0e-12, step / np.maximum(squared, 1.0e-12), 0.0)
        points[rows] = points[rows] - scale[:, None] * direction
        active = rows
    if active.size:
        values[active], gradients[active] = _evaluate_in_chunks(
            points[active], atoms, radii, config
        )
    return points, values, gradients


def _deduplicate(points: NDArray[np.float64], radius: float) -> NDArray[np.int64]:
    """Greedily keep points no closer than ``radius`` to an already-kept point.

    Input: ``[P, 3]`` points. Output: indices of the kept points, ascending. A point is
    discarded only by a surviving point of lower index, so sweeping the close pairs in
    ascending order of their lower index settles every decision in one pass. The result
    is deterministic, so a fixed seed yields a fixed point cloud.
    """
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    kept = np.ones(len(points), dtype=bool)
    if pairs.size:
        # query_pairs yields i < j; ordering by i makes kept[i] final when it is read.
        for lower, higher in pairs[np.argsort(pairs[:, 0], kind="stable")]:
            if kept[lower]:
                kept[higher] = False
    return np.flatnonzero(kept)


def _curvature(
    points: NDArray[np.float64], normals: NDArray[np.float64], radius: float
) -> NDArray[np.float64]:
    """Estimate curvature as the mean normal deviation over a fixed-radius neighbourhood.

    Input: ``[P, 3]`` points and unit normals. Output: ``[P]`` values of
    ``mean_{j' in N(j)} (1 - n_j . n_j')``, which is zero on a plane and approaches
    ``radius^2 / (4 r^2)`` on a sphere of radius ``r``. Isolated points report zero,
    the planar value, since no neighbour testifies to any bending.
    """
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    totals = np.zeros(len(points), dtype=np.float64)
    counts = np.zeros(len(points), dtype=np.int64)
    if pairs.size:
        deviation = 1.0 - np.einsum("pk,pk->p", normals[pairs[:, 0]], normals[pairs[:, 1]])
        # Each unordered pair testifies about both of its endpoints.
        np.add.at(totals, pairs[:, 0], deviation)
        np.add.at(totals, pairs[:, 1], deviation)
        np.add.at(counts, pairs[:, 0], 1)
        np.add.at(counts, pairs[:, 1], 1)
    return np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)


def generate_surface(
    positions: NDArray[np.float32],
    atomic_numbers: NDArray[np.int16],
    config: SurfaceConfig,
    seed: int,
) -> Surface:
    """Build the oriented surface point cloud of one chain.

    Input: ``[N, 3]`` atom positions, ``[N]`` atomic numbers, the surface configuration,
    and a seed that makes candidate sampling reproducible. Output: a validated
    ``Surface``. Guarantees: every returned point satisfies
    ``|Phi(x) - target_level| <= project_tolerance``, no two points lie within
    ``dedup_radius``, and normals point away from the molecule.

    Raises ``ValueError`` if the inputs disagree or no candidate converges.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must be [N, 3]")
    if positions.shape[0] == 0:
        raise ValueError("cannot build a surface for an empty atom set")
    if atomic_numbers.shape != (positions.shape[0],):
        raise ValueError("atomic_numbers must align with positions")
    if not np.isfinite(positions).all():
        raise ValueError("positions contain non-finite values")

    radii = atom_radii(atomic_numbers)
    rng = np.random.default_rng(seed)
    candidates = _sample_candidates(positions, radii, config, rng)
    candidates = _order_by_locality(candidates)
    points, values, gradients = _project(candidates, positions, radii, config)

    converged = np.abs(values - config.target_level) <= config.project_tolerance
    lengths = np.linalg.norm(gradients, axis=1)
    usable = converged & (lengths > 1.0e-6) & np.isfinite(points).all(axis=1)
    if not usable.any():
        raise ValueError("no candidate point converged onto the level set")
    rejected = int((~usable).sum())
    if rejected > len(usable) // 2:
        warnings.warn(
            f"{rejected} of {len(usable)} surface candidates failed to converge",
            stacklevel=2,
        )
    points = points[usable]
    normals = gradients[usable] / lengths[usable, None]

    keep = _deduplicate(points, config.dedup_radius)
    points = points[keep]
    normals = normals[keep]
    curvature = _curvature(points, normals, config.curvature_radius)
    point_to_atom = cKDTree(positions).query(points, k=1)[1]

    surface = Surface(
        points=points.astype(np.float32),
        normals=normals.astype(np.float32),
        curvature=curvature.astype(np.float32),
        point_to_atom=point_to_atom.astype(np.int32),
    )
    surface.validate()
    return surface
