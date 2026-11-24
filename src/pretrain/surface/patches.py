"""Partition a surface point cloud into Morton-ordered local patches.

Patch centres come from farthest-point sampling at ``downsample_ratio``; each patch
gathers its ``patch_size`` nearest surface points; the patches are then linearised by a
Morton (Z-order) space-filling curve so a sequence model can consume them while
preserving spatial locality.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from pretrain.config import PretrainConfig

#: Bits per axis in the Morton code. Three axes at 21 bits fit a signed 64-bit integer.
MORTON_BITS = 21


@dataclass(frozen=True)
class Patches:
    """Local surface patches in Morton order.

    ``centers`` are ``[M, 3]`` coordinates of the sampled centre points, ``center_index``
    their ``[M]`` indices into the surface cloud, and ``member_index`` the ``[M, Kp]``
    indices of each patch's nearest points. Row ``m`` of every array refers to the same
    patch, and rows are ordered along the space-filling curve.
    """

    centers: NDArray[np.float32]
    center_index: NDArray[np.int32]
    member_index: NDArray[np.int32]

    @property
    def n_patches(self) -> int:
        """Number of patches ``M``."""
        return int(self.centers.shape[0])

    @property
    def patch_size(self) -> int:
        """Points gathered per patch ``Kp``."""
        return int(self.member_index.shape[1])

    def validate(self, n_points: int) -> None:
        """Prove the patch arrays agree with each other and with the source cloud."""
        m = self.n_patches
        if m == 0:
            raise ValueError("surface produced no patches")
        if self.centers.shape != (m, 3):
            raise ValueError("centers must be [M, 3]")
        if self.center_index.shape != (m,):
            raise ValueError("center_index must be [M]")
        if self.member_index.ndim != 2 or self.member_index.shape[0] != m:
            raise ValueError("member_index must be [M, Kp]")
        for name in ("center_index", "member_index"):
            array = getattr(self, name)
            if array.size and (int(array.min()) < 0 or int(array.max()) >= n_points):
                raise ValueError(f"{name} leaves the surface point cloud")
        if not np.isfinite(self.centers).all():
            raise ValueError("centers contain non-finite values")


def morton_code(points: NDArray[np.float64]) -> NDArray[np.int64]:
    """Interleave quantised coordinates into a Z-order key.

    Input: ``[M, 3]`` coordinates. Output: ``[M]`` codes whose ascending order visits
    space in a locality-preserving sweep. Coordinates are min-max scaled per axis before
    quantisation, so the code is invariant to translation and to uniform scaling of the
    cloud but not to rotation - exactly the ordering the design intends.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("morton_code expects [M, 3] points")
    lowest = points.min(axis=0)
    span = points.max(axis=0) - lowest
    span[span <= 0.0] = 1.0
    limit = (1 << MORTON_BITS) - 1
    quantised = np.clip(((points - lowest) / span * limit).astype(np.int64), 0, limit)
    codes = np.zeros(len(points), dtype=np.int64)
    for bit in range(MORTON_BITS):
        for axis in range(3):
            codes |= ((quantised[:, axis] >> bit) & 1) << (3 * bit + axis)
    return codes


def farthest_point_sample(points: NDArray[np.float64], count: int) -> NDArray[np.int64]:
    """Select ``count`` indices that greedily maximise the minimum pairwise distance.

    Input: ``[P, 3]`` points and the number to select. Output: ``[count]`` indices in
    selection order, starting from point 0 so the result is deterministic. Guarantees
    that each chosen point is the one farthest from all previously chosen points.
    """
    total = len(points)
    if count < 1:
        raise ValueError("count must be at least 1")
    if count > total:
        raise ValueError("cannot sample more centres than points")
    chosen = np.empty(count, dtype=np.int64)
    chosen[0] = 0
    distances = cdist(points[:1], points)
    candidate = np.empty_like(distances)
    for step in range(1, count):
        pick = int(np.argmax(distances))
        chosen[step] = pick
        cdist(points[pick : pick + 1], points, out=candidate)
        np.minimum(distances, candidate, out=distances)
    return chosen


def build_patches(points: NDArray[np.float32], config: PretrainConfig, label: str = "") -> Patches:
    """Sample patch centres, gather their neighbourhoods and order them along a curve.

    Input: ``[P, 3]`` surface points, the pretraining configuration, and an optional
    chain label used only in warnings. Output: validated ``Patches`` with
    ``M = min(max(1, round(rho * P)), max_patches)`` rows in Morton order.

    Two shortfalls are warned about rather than hidden: a cloud holding fewer than
    ``patch_size`` points makes patch membership repeat points, and a chain large
    enough to exceed ``max_patches`` has its centre count capped. The cap keeps the
    farthest-point prefix, so the surface stays fully covered, only more coarsely.
    """
    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("build_patches expects [P, 3] points")
    total = len(coordinates)
    if total == 0:
        raise ValueError("cannot build patches from an empty cloud")

    requested = max(1, min(total, int(round(config.downsample_ratio * total))))
    count = min(requested, config.max_patches)
    if count < requested:
        warnings.warn(
            f"{label or 'chain'}: patch count capped at {count} of {requested} "
            f"({total} surface points); the farthest-point prefix still covers the "
            "whole surface, at a coarser spacing",
            stacklevel=2,
        )
    centre_rows = farthest_point_sample(coordinates, count)

    size = config.patch_size
    if total < size:
        warnings.warn(
            f"surface has {total} points, fewer than patch_size {size}; "
            "patch membership repeats points",
            stacklevel=2,
        )
    neighbours = cKDTree(coordinates).query(coordinates[centre_rows], k=min(size, total))[1]
    neighbours = np.atleast_2d(neighbours)
    if neighbours.shape[1] < size:
        padding = np.repeat(neighbours[:, -1:], size - neighbours.shape[1], axis=1)
        neighbours = np.concatenate([neighbours, padding], axis=1)

    order = np.argsort(morton_code(coordinates[centre_rows]), kind="stable")
    patches = Patches(
        centers=coordinates[centre_rows][order].astype(np.float32),
        center_index=centre_rows[order].astype(np.int32),
        member_index=neighbours[order].astype(np.int32),
    )
    patches.validate(total)
    return patches
