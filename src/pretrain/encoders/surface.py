"""The surface encoder: a pretraining-only scaffold, discarded at export.

Three stages, following SurfBind:

1. a quasi-geodesic point convolution over each point's nearest neighbours, using the
   invariant point-pair features and a Gaussian window on distance;
2. pooling each patch's member points into one patch embedding;
3. a SurfFormer - self-attention over the patches of a chain, biased by a radial basis
   of patch-centre distance and offset by a sinusoidal encoding of Morton rank.

Attention runs on the padded ``[G, M, D]`` form, so patches never attend across chains.
"""

import torch
from torch import Tensor, nn

from pretrain.config import PretrainConfig
from pretrain.data.collate import PretrainBatch, from_padded, to_padded
from pretrain.encoders.geometry import (
    GaussianBasis,
    point_pair_features,
    sinusoidal_positions,
)

#: Components of a point-pair feature: distance and three direction cosines.
PAIR_FEATURE_WIDTH = 4

#: Per-point scalar inputs: curvature plus the chemistry channels.
CURVATURE_CHANNELS = 1


class QuasiGeodesicLayer(nn.Module):
    """One invariant convolution over a point's geodesic neighbourhood.

    Neighbour contributions are weighted by a Gaussian window on distance, so nearby
    points dominate and the operator degrades smoothly as a neighbourhood thins.
    """

    def __init__(self, width: int, basis_bins: int, cutoff: float):
        super().__init__()
        self.basis = GaussianBasis(basis_bins, cutoff)
        self.filter = nn.Sequential(
            nn.Linear(PAIR_FEATURE_WIDTH + basis_bins, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        self.cutoff = cutoff

    def forward(
        self, features: Tensor, points: Tensor, normals: Tensor, neighbors: Tensor
    ) -> Tensor:
        """Input ``[P, D]`` features and ``[P, K]`` neighbour indices; output ``[P, D]``."""
        pair = point_pair_features(
            points.unsqueeze(1),
            normals.unsqueeze(1),
            points[neighbors],
            normals[neighbors],
        )
        distance = pair[..., 0]
        weights = torch.exp(-0.5 * (distance / self.cutoff) ** 2).unsqueeze(-1)
        descriptor = torch.cat(
            [pair, self.basis(distance.reshape(-1)).view(*pair.shape[:2], -1)], -1
        )
        messages = self.filter(descriptor) * features[neighbors] * weights
        pooled = messages.sum(dim=1) / weights.sum(dim=1).clamp(min=1.0e-6)
        return self.norm(features + self.update(torch.cat([features, pooled], dim=1)))


class SurfFormerLayer(nn.Module):
    """Multi-head self-attention over a chain's patches with a geometric bias."""

    def __init__(self, width: int, heads: int, basis_bins: int):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.project = nn.Linear(width, width)
        self.distance_bias = nn.Linear(basis_bins, heads)
        self.norm_attention = nn.LayerNorm(width)
        self.norm_feedforward = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
        )

    def forward(self, features: Tensor, bias: Tensor, mask: Tensor) -> Tensor:
        """Input ``[G, M, D]`` features, ``[G, M, M, bins]`` distance basis, and a mask.

        ``mask`` is ``[G, M]`` to say which patches may be attended to at all, or
        ``[G, M, M]`` to say per query which keys it may read. The second form is what
        lets objective B hide a patch from its neighbours while leaving it able to see
        itself.
        """
        chains, patches, _ = features.shape
        normed = self.norm_attention(features)

        def split(tensor: Tensor) -> Tensor:
            return tensor.view(chains, patches, self.heads, self.head_width).transpose(1, 2)

        scores = torch.einsum("ghqd,ghkd->ghqk", split(self.query(normed)), split(self.key(normed)))
        scores = scores / self.head_width**0.5
        scores = scores + self.distance_bias(bias).permute(0, 3, 1, 2)
        # Padded patches must never receive attention mass.
        allowed = mask[:, None, None, :] if mask.ndim == 2 else mask[:, None, :, :]
        scores = scores.masked_fill(~allowed, float("-inf"))
        attention = torch.softmax(scores, dim=-1)
        mixed = torch.einsum("ghqk,ghkd->ghqd", attention, split(self.value(normed)))
        mixed = mixed.transpose(1, 2).reshape(chains, patches, -1)
        features = features + self.project(mixed)
        return features + self.feedforward(self.norm_feedforward(features))


class SurfaceEncoder(nn.Module):
    """Surface points and patches to per-patch embeddings.

    ``forward`` returns ``[M, feature_dim]`` in the batch's flat patch order, so it
    lines up row for row with the atomic region embeddings the objectives compare it to.
    """

    def __init__(self, config: PretrainConfig, chemistry_channels: int):
        super().__init__()
        self.config = config
        width = config.feature_dim
        self.point_input = nn.Linear(CURVATURE_CHANNELS + chemistry_channels, width)
        self.point_layers = nn.ModuleList(
            QuasiGeodesicLayer(width, config.rbf_bins, config.point_cutoff)
            for _ in range(config.point_layers)
        )
        self.patch_pool = nn.Sequential(
            nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.patch_basis = GaussianBasis(config.rbf_bins, config.patch_bias_cutoff)
        self.surface_layers = nn.ModuleList(
            SurfFormerLayer(width, config.surface_heads, config.rbf_bins)
            for _ in range(config.surface_layers)
        )
        self.output_norm = nn.LayerNorm(width)

    def encode_points(self, batch: PretrainBatch) -> Tensor:
        """Run the point convolution stack; output ``[P, feature_dim]``."""
        scalars = torch.cat([batch.curvature.unsqueeze(1), batch.chemistry], dim=1)
        features = self.point_input(scalars)
        for layer in self.point_layers:
            features = layer(features, batch.points, batch.normals, batch.point_neighbors)
        return features

    def pool_patches(self, point_features: Tensor, batch: PretrainBatch) -> Tensor:
        """Pool each patch's member points; output ``[M, feature_dim]``.

        Mean and max are concatenated: the mean carries the patch's average character
        and the max its most distinctive point, which a mean alone washes out.
        """
        members = point_features[batch.patch_members]
        return self.patch_pool(torch.cat([members.mean(dim=1), members.amax(dim=1)], dim=1))

    def contextualize(
        self, patch_features: Tensor, batch: PretrainBatch, visible: Tensor | None = None
    ) -> Tensor:
        """Mix pooled patches with the geometry-biased transformer.

        Input: ``[M, feature_dim]`` pooled patches and, optionally, an ``[M]`` boolean
        saying which patches may be *attended to*. Output: ``[M, feature_dim]``.

        ``visible`` is how objective B stops leaking. With it, a patch cannot read a
        hidden patch's content, so the only route from a hidden patch to the decoder
        runs through the atoms beneath it. A patch always keeps itself as a key, which
        costs nothing for a visible patch (it was a key anyway) and keeps a hidden
        patch's own row finite rather than an all ``-inf`` softmax. Hidden rows are
        discarded by the decoder, but a NaN here would still poison the backward pass.
        """
        padded, mask = to_padded(patch_features, batch.patch_batch, batch.n_chains)
        centers, _ = to_padded(batch.patch_centers, batch.patch_batch, batch.n_chains)

        order = sinusoidal_positions(padded.shape[1], padded.shape[2], padded.device)
        padded = padded + order.unsqueeze(0)

        attend = mask
        if visible is not None:
            padded_visible, _ = to_padded(
                visible.to(patch_features.dtype).unsqueeze(1), batch.patch_batch, batch.n_chains
            )
            keys = (padded_visible.squeeze(-1) > 0.5) & mask
            identity = torch.eye(mask.shape[1], dtype=torch.bool, device=mask.device)
            # [G, query, key]: every query additionally keeps itself.
            attend = (keys.unsqueeze(1) | identity.unsqueeze(0)) & mask.unsqueeze(1)
            # Padding rows, and any chain that happens to hide every patch, would
            # otherwise face an all -inf softmax. Their outputs are discarded, but the
            # NaN would survive into the backward pass, so fall back to the plain mask.
            empty = ~attend.any(dim=2, keepdim=True)
            attend = torch.where(empty, mask.unsqueeze(1).expand_as(attend), attend)

        separation = torch.cdist(centers, centers)
        bias = self.patch_basis(separation.reshape(-1)).view(*separation.shape, -1)
        for layer in self.surface_layers:
            padded = layer(padded, bias, attend)
        features = from_padded(self.output_norm(padded), mask)
        if not torch.isfinite(features).all():
            raise ValueError("surface encoder produced non-finite features")
        return features

    def forward(self, batch: PretrainBatch, visible: Tensor | None = None) -> Tensor:
        """Encode every patch in the batch; output ``[M, feature_dim]``."""
        return self.contextualize(
            self.pool_patches(self.encode_points(batch), batch), batch, visible
        )
