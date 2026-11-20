"""Objective B: rebuild a hidden patch from the atoms beneath it.

The decoder sees the visible patches' surface embeddings and, in place of each hidden
patch, that patch's *atomic region* embedding. It must then recover the hidden patch's
discrete code, its point geometry and its chemistry. Because every prediction for a
hidden patch is produced from atomic information, the gradient of each term flows back
through the region embedding into the atomic encoder: this loss is the
atoms-to-surface operator the stage is built around.

    L_code = CE(logits_m, kappa*_m)
    L_geo  = Chamfer(P_hat_m, P_m) + || kappa_hat_m - kappa_m ||^2
    L_chem = || c_hat_m - c_m ||^2
    L_B    = L_code + alpha_geo L_geo + alpha_chem L_chem

Patch geometry targets are expressed relative to the patch centre, so the objective is
invariant to where the chain sits in space.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pretrain.config import PretrainConfig
from pretrain.data.collate import PretrainBatch, from_padded, to_padded
from pretrain.encoders.geometry import GaussianBasis, sinusoidal_positions
from pretrain.encoders.surface import SurfFormerLayer


@dataclass(frozen=True)
class PatchTargets:
    """What a hidden patch must be rebuilt into, all in the patch's own frame."""

    points: Tensor  # [M, Kp, 3] member points relative to the patch centre
    curvature: Tensor  # [M] mean curvature over the patch's points
    chemistry: Tensor  # [M, C] mean chemistry over the patch's points


def patch_targets(batch: PretrainBatch) -> PatchTargets:
    """Derive every patch's reconstruction targets from the batch.

    Input: a validated batch. Output: ``PatchTargets`` with one row per patch, points
    centred on the patch centre so the targets carry shape rather than position.
    """
    members = batch.patch_members
    relative = batch.points[members] - batch.patch_centers.unsqueeze(1)
    return PatchTargets(
        points=relative,
        curvature=batch.curvature[members].mean(dim=1),
        chemistry=batch.chemistry[members].mean(dim=1),
    )


def chamfer_distance(predicted: Tensor, target: Tensor) -> Tensor:
    """Symmetric squared Chamfer distance between two equal-sized point sets.

    Input: ``[M, Kp, 3]`` predicted and target point sets. Output: ``[M]`` distances,
    the mean over predicted points of the squared distance to the nearest target point
    plus the mean over target points of the squared distance to the nearest predicted
    one. Zero exactly when the sets coincide.
    """
    if predicted.shape != target.shape or predicted.ndim != 3:
        raise ValueError("chamfer_distance expects matching [M, Kp, 3] point sets")
    squared = torch.cdist(predicted, target).pow(2)
    return squared.min(dim=2).values.mean(dim=1) + squared.min(dim=1).values.mean(dim=1)


class MaskedPatchDecoder(nn.Module):
    """Rebuild hidden patches from visible surface context and their own atoms.

    ``forward`` returns the per-term losses over the hidden patches only. The decoder
    is pretraining scaffold: it is never exported.
    """

    def __init__(self, config: PretrainConfig, chemistry_channels: int):
        super().__init__()
        self.config = config
        width = config.feature_dim
        self.chemistry_channels = chemistry_channels
        self.region_input = nn.Linear(width, width)
        self.visible_input = nn.Linear(width, width)
        self.patch_basis = GaussianBasis(config.rbf_bins, config.patch_bias_cutoff)
        self.layers = nn.ModuleList(
            SurfFormerLayer(width, config.surface_heads, config.rbf_bins)
            for _ in range(config.decoder_layers)
        )
        self.norm = nn.LayerNorm(width)
        self.code_head = nn.Linear(width, config.codebook_size)
        self.point_head = nn.Linear(width, config.patch_size * 3)
        self.curvature_head = nn.Linear(width, 1)
        self.chemistry_head = nn.Linear(width, chemistry_channels)

    def decode(
        self, patch_features: Tensor, region_features: Tensor, masked: Tensor, batch: PretrainBatch
    ) -> Tensor:
        """Run the decoder over the mixed visible/hidden token sequence.

        Input: ``[M, D]`` surface and region embeddings, a ``[M]`` boolean mask and the
        batch. Output: ``[M, D]`` decoded tokens in the flat patch order.
        """
        tokens = torch.where(
            masked.unsqueeze(1),
            self.region_input(region_features),
            self.visible_input(patch_features),
        )
        padded, mask = to_padded(tokens, batch.patch_batch, batch.n_chains)
        centers, _ = to_padded(batch.patch_centers, batch.patch_batch, batch.n_chains)
        padded = padded + sinusoidal_positions(
            padded.shape[1], padded.shape[2], padded.device
        ).unsqueeze(0)
        separation = torch.cdist(centers, centers)
        bias = self.patch_basis(separation.reshape(-1)).view(*separation.shape, -1)
        for layer in self.layers:
            padded = layer(padded, bias, mask)
        return from_padded(self.norm(padded), mask)

    def forward(
        self,
        patch_features: Tensor,
        region_features: Tensor,
        code_indices: Tensor,
        masked: Tensor,
        batch: PretrainBatch,
    ) -> dict[str, Tensor]:
        """Score the reconstruction of every hidden patch.

        Output keys: ``code``, ``geometry``, ``chemistry`` and ``total``, each a scalar.
        Raises ``ValueError`` if no patch is hidden, since objective B would then have
        no signal and silently contribute zero.
        """
        if not bool(masked.any()):
            raise ValueError("objective B needs at least one masked patch")
        decoded = self.decode(patch_features, region_features, masked, batch)[masked]
        targets = patch_targets(batch)

        code = F.cross_entropy(self.code_head(decoded), code_indices[masked])
        points = self.point_head(decoded).view(-1, self.config.patch_size, 3)
        geometry = chamfer_distance(points, targets.points[masked]).mean()
        curvature = F.mse_loss(self.curvature_head(decoded).squeeze(1), targets.curvature[masked])
        chemistry = F.mse_loss(self.chemistry_head(decoded), targets.chemistry[masked])

        total = (
            self.config.code_loss_weight * code
            + self.config.alpha_geo * (geometry + curvature)
            + self.config.alpha_chem * chemistry
        )
        return {
            "code": code,
            "geometry": geometry,
            "curvature": curvature,
            "chemistry": chemistry,
            "total": total,
        }
