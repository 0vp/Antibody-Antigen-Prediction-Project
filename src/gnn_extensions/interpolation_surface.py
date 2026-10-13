"""Feature-aware bipartite patch-to-residue decoding on the surface baseline.

PointNet++ (Qi et al., NeurIPS2017, Sec3.4) motivates the unchanged three-neighbor
inverse-square baseline. Local vector attention is adapted from Point Transformer
(Zhao et al., ICCV2021). This is a component hypothesis, not either reproduction.
Only own-antigen patch/residue distances determine edges; no binding pose enters.
"""
from __future__ import annotations

import torch
from torch import nn

from .asep_surface_models import SurfSurfaceModel
from .asep_surface_batch import _collate, _point_and_residue, _patches, _interpolate


VARIANTS = ("baseline", "interpolation_control", "interpolation_graph")


class BipartiteVectorInterpolation(nn.Module):
    """Channel-wise messages on the same3nearest patch-to-residue edges.

The control retains every parameter and distance input, substituting the target's
baseline context for every source-patch feature. It can learn a nonlinear
geometry/context update but cannot distinguish the actual neighboring features.
"""
    def __init__(self, dim=64, rbfs=8, initial_gate=.1, neighbor_features=True):
        super().__init__()
        if rbfs < 2:
            raise ValueError("At least two radial bases required")
        self.neighbor_features = neighbor_features
        self.register_buffer("centers", torch.linspace(0., 30., rbfs))
        self.width = 30./(rbfs-1)
        self.query = nn.Linear(2*dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.geometry = nn.Sequential(nn.Linear(rbfs, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.correction = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(initial_gate)))

    def forward(self, residue, context, node_pos, centers, patch):
        distance, neighbors = torch.cdist(node_pos, centers).topk(min(3, len(centers)), largest=False)
        source = patch[neighbors] if self.neighbor_features else context[:, None].expand(-1, neighbors.shape[1], -1)
        radial = torch.exp(-((distance[..., None]-self.centers)/self.width).square())
        positional = self.geometry(radial)
        query = self.query(torch.cat([residue, context], dim=-1))[:, None]
        weight = self.score(query-self.key(source)+positional).softmax(dim=1)
        message = self.value(source)+positional
        aggregate = (weight*message).sum(dim=1)
        return context+self.gate.tanh()*self.correction(self.norm(aggregate))


class InterpolationSurfaceModel(nn.Module):
    """Keep common surface/patch/coarse/fine paths; refine interpolation only."""
    def __init__(self, encoder_class, variant="interpolation_graph", dim=64, rbfs=8, initial_gate=.1):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown interpolation variant: {variant}")
        self.variant = variant
        self.base = SurfSurfaceModel(encoder_class, "baseline", dim=dim)
        self.interpolation = None if variant == "baseline" else BipartiteVectorInterpolation(
            dim, rbfs, initial_gate, variant == "interpolation_graph")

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
        if self.interpolation is not None:
            pieces = []
            offset = 0
            for index, size in enumerate(g["residue_sizes"]):
                pieces.append(self.interpolation(residue[offset:offset+size], context[offset:offset+size],
                                                 g["node_pos"][index], centers_g[index], patch_g[index]))
                offset += size
            context = torch.cat(pieces)
        node = base.fine_head(torch.cat([residue, context], dim=-1)).squeeze(-1)
        return [dict(node=piece, coarse=coarse[index], group_index=groups[index])
                for index, piece in enumerate(node.split(g["residue_sizes"]))]
