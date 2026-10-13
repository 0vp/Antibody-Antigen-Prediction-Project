"""Dense frozen structure-GNN features alongside the unchanged surface pathway.

The fixed random encoder control has identical geometry, features and downstream
trainable size. Capacity uses only a fixed projection of existing sequence PLM.
No encoder is trained with epitope labels; only the small fusion head is trained.
"""
from __future__ import annotations

import torch
from torch import nn

from .asep_surface_models import SurfSurfaceModel
from .asep_surface_batch import _collate, _point_and_residue, _patches, _interpolate

VARIANTS = ("baseline", "capacity", "random", "pretrained")


class MPNNSurfaceModel(nn.Module):
    def __init__(self, encoder_class, variant="pretrained", dim=64, initial_gate=.1):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown structural transfer variant: {variant}")
        self.variant, self.dim = variant, dim
        self.base = SurfSurfaceModel(encoder_class, "baseline", dim=dim)
        generator = torch.Generator().manual_seed(20261013)
        basis, _ = torch.linalg.qr(torch.randn(480, 129, generator=generator), mode="reduced")
        self.register_buffer("capacity_projection", basis.T.contiguous())
        if variant != "baseline":
            self.feature_norm = nn.LayerNorm(129)
            self.fusion = nn.Sequential(nn.Linear(2*dim+129, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.gate = nn.Parameter(torch.tensor(float(initial_gate)))

    def forward(self, sample):
        return self.forward_batch([sample])[0]

    def forward_batch(self, samples):
        if not samples:
            return []
        for key in ("ag_surface", "ab_surface"):
            if len({len(sample[key]["patch_index"]) for sample in samples}) != 1:
                return [self.forward(sample) for sample in samples]
        base = self.base
        b, g = _collate(samples, "b"), _collate(samples, "g")
        point_b, _ = _point_and_residue(base, b, "b")
        point_g, residue = _point_and_residue(base, g, "g")
        patch_b, centers_b, _ = _patches(b, point_b, base.points_per_patch)
        patch_g, centers_g, groups = _patches(g, point_g, base.points_per_patch)
        distance_b, distance_g = torch.cdist(centers_b, centers_b), torch.cdist(centers_g, centers_g)
        for encoder in base.patch_encoder:
            next_g = encoder(patch_g, patch_b, distance_g)
            next_b = encoder(patch_b, patch_g, distance_b)
            patch_g, patch_b = next_g, next_b
        coarse = base.coarse_head(patch_g).squeeze(-1)
        context = _interpolate(g["node_pos"], centers_g, patch_g)
        if self.variant != "baseline":
            if self.variant == "capacity":
                features = torch.cat([sample["x_g"] for sample in samples])@self.capacity_projection.T
            else:
                features = torch.cat([sample[f"mpnn_{self.variant}"] for sample in samples])
            if features.shape != (len(residue), 129) or not torch.isfinite(features).all():
                raise ValueError("Aligned finite frozen full-backbone features required")
            correction = self.fusion(torch.cat([residue, context, self.feature_norm(features)], -1))
            residue = residue+self.gate.tanh()*correction
        node = base.fine_head(torch.cat([residue, context], dim=-1)).squeeze(-1)
        return [dict(node=piece, coarse=coarse[index], group_index=groups[index])
                for index, piece in enumerate(node.split(g["residue_sizes"]))]
