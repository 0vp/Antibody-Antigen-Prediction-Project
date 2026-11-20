"""The exact atom region behind each surface patch: pretraining's free supervision.

A patch's atomic region is every atom within ``atom_region_radius`` of its centre:

    A_m = { i : || x_i - c_m || <= R_region }.

Pooling the atomic encoder over ``A_m`` gives the region embedding that objective A
aligns with the patch embedding and that objective B decodes the patch from. Because the
region is defined by geometry alone, it needs no labels - which is what makes the whole
stage self-supervised.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from pretrain.config import PretrainConfig


@dataclass(frozen=True)
class Correspondence:
    """Patch-to-atom membership in coordinate (COO) form.

    ``patch_index`` and ``atom_index`` are parallel ``[T]`` arrays listing every
    (patch, atom) membership once, sorted by patch. ``counts`` is ``[M]`` and sums to
    ``T``. The COO form is what a scatter-mean consumes directly, with no padding.
    """

    patch_index: NDArray[np.int32]
    atom_index: NDArray[np.int32]
    counts: NDArray[np.int32]

    @property
    def n_patches(self) -> int:
        """Number of patches this correspondence covers."""
        return int(self.counts.shape[0])

    def validate(self, n_patches: int, n_atoms: int) -> None:
        """Prove the membership lists agree with the patch and atom tables."""
        if self.counts.shape != (n_patches,):
            raise ValueError("counts must have one entry per patch")
        if self.patch_index.shape != self.atom_index.shape:
            raise ValueError("patch_index and atom_index must be parallel")
        if int(self.counts.sum()) != self.patch_index.shape[0]:
            raise ValueError("counts must sum to the number of memberships")
        if self.patch_index.size:
            if int(self.patch_index.min()) < 0 or int(self.patch_index.max()) >= n_patches:
                raise ValueError("patch_index leaves the patch table")
            if int(self.atom_index.min()) < 0 or int(self.atom_index.max()) >= n_atoms:
                raise ValueError("atom_index leaves the atom table")
            if np.any(np.diff(self.patch_index) < 0):
                raise ValueError("patch_index must be sorted")
        if np.any(self.counts < 0):
            raise ValueError("counts must not be negative")


def atom_neighborhoods(
    centers: NDArray[np.float32], positions: NDArray[np.float32], config: PretrainConfig
) -> Correspondence:
    """List the atoms inside each patch's region.

    Input: ``[M, 3]`` patch centres, ``[N, 3]`` atom positions and the configuration.
    Output: a validated ``Correspondence`` containing exactly the pairs ``(m, i)`` with
    ``||x_i - c_m|| <= atom_region_radius``. The boundary is inclusive.

    A patch whose region is empty is reported through ``warnings.warn`` and contributes
    no membership, so a downstream mean must mask it rather than divide by zero.
    """
    centers = np.asarray(centers, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("centers must be [M, 3]")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must be [N, 3]")
    if len(positions) == 0:
        raise ValueError("cannot build a correspondence without atoms")

    groups = cKDTree(positions).query_ball_point(centers, config.atom_region_radius, workers=1)
    counts = np.fromiter((len(group) for group in groups), dtype=np.int32, count=len(groups))
    empty = int(np.count_nonzero(counts == 0))
    if empty:
        warnings.warn(
            f"{empty} of {len(groups)} patches have no atom within {config.atom_region_radius} A",
            stacklevel=2,
        )
    atom_index = (
        np.concatenate([np.sort(np.asarray(group, dtype=np.int32)) for group in groups])
        if counts.sum()
        else np.empty(0, dtype=np.int32)
    )
    correspondence = Correspondence(
        patch_index=np.repeat(np.arange(len(groups), dtype=np.int32), counts),
        atom_index=atom_index.astype(np.int32),
        counts=counts,
    )
    correspondence.validate(len(centers), len(positions))
    return correspondence
