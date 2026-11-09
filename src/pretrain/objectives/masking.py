"""Choose which patches to hide from the reconstruction decoder.

Patches overlap, so masking must be decided per patch rather than by carving the
surface into disjoint regions: the point is to hide a patch's *embedding* while its
neighbours, which share points with it, stay visible. Exactly ``round(delta * M)``
patches are hidden in each chain, independently of the other chains in the batch, so
the masked fraction does not drift with batch composition.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PatchMask:
    """Which patches are hidden, as parallel boolean views over the flat patch table."""

    masked: Tensor  # [M] bool, true where the patch is hidden
    visible: Tensor  # [M] bool, exactly ~masked

    @property
    def n_masked(self) -> int:
        """Number of hidden patches in the batch."""
        return int(self.masked.sum())

    def validate(self) -> None:
        """Prove the two views partition the patch table."""
        if self.masked.shape != self.visible.shape:
            raise ValueError("masked and visible must have the same shape")
        if bool((self.masked & self.visible).any()):
            raise ValueError("a patch is both masked and visible")
        if not bool((self.masked | self.visible).all()):
            raise ValueError("a patch is neither masked nor visible")


def mask_patches(
    patch_batch: Tensor, n_chains: int, ratio: float, generator: torch.Generator
) -> PatchMask:
    """Hide ``round(ratio * M)`` of each chain's patches.

    Input: ``[M]`` chain ids for the flat patch table, the number of chains, the mask
    ratio and a seeded generator. Output: a validated ``PatchMask``.

    Guarantees: masked and visible partition the table; each chain hides
    ``round(ratio * M_g)`` patches, clamped so at least one patch stays visible and at
    least one is hidden whenever the chain has two or more, since a decoder needs both.
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError("ratio must lie strictly inside (0, 1)")
    if patch_batch.ndim != 1:
        raise ValueError("patch_batch must be [M]")
    masked = torch.zeros_like(patch_batch, dtype=torch.bool)
    for chain in range(n_chains):
        rows = torch.nonzero(patch_batch == chain, as_tuple=False).flatten()
        count = rows.numel()
        if count == 0:
            continue
        hidden = int(round(ratio * count))
        hidden = max(1, min(hidden, count - 1)) if count > 1 else 0
        if hidden == 0:
            continue
        # Draw on the generator's own device, then move the chosen indices. A
        # generator can only drive ``randperm`` on its own device, and keeping the
        # draw on the seeded CPU generator makes the mask identical whether the batch
        # lives on CPU or GPU, which is what the run's determinism claim rests on.
        order = torch.randperm(count, generator=generator, device=generator.device)
        masked[rows[order[:hidden].to(rows.device)]] = True
    mask = PatchMask(masked=masked, visible=~masked)
    mask.validate()
    return mask
