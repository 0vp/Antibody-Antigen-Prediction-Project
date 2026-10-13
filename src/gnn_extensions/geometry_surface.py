"""Distance-conditioned residual graph refinement of a strong surface baseline.

Common PLM, surface patch attention, coarse head and fine head are retained.
Only an additive fine-resolution correction is learned. The geometry control
uses the identical parameters and own-partner geometry, replacing every source
feature by its target feature; it cannot communicate neighboring node features.
This is an adaptation, not an EpiFormer/EGNN reproduction.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax

from .asep_surface_models import SurfSurfaceModel
from .asep_surface_batch import _collate, _point_and_residue, _patches, _interpolate


VARIANTS = ("baseline", "geometry_control", "geometry_graph")


def native_geometry(pos, edge_index):
    """Five invariant descriptors: log degree and CA-distance mean/std/min/max."""
    source, target = edge_index
    distance = (pos[source]-pos[target]).norm(dim=-1)
    degree = torch.bincount(target, minlength=len(pos)).to(pos.dtype)
    mean = pos.new_zeros(len(pos)).index_add_(0, target, distance)/degree.clamp_min(1)
    second = pos.new_zeros(len(pos)).index_add_(0, target, distance.square())/degree.clamp_min(1)
    minimum = pos.new_full((len(pos),), float("inf"))
    maximum = pos.new_zeros(len(pos))
    minimum.scatter_reduce_(0, target, distance, reduce="amin", include_self=True)
    maximum.scatter_reduce_(0, target, distance, reduce="amax", include_self=True)
    minimum = torch.where(degree > 0, minimum, torch.zeros_like(minimum))
    return torch.stack([degree.log1p()/3, mean/10,
                        (second-mean.square()).clamp_min(0).sqrt()/10,
                        minimum/10, maximum/10], dim=-1), distance


class DistanceMessage(nn.Module):
    """Invariant, feature-conditioned local attention with a residual update."""
    def __init__(self, dim, rbfs=8, neighbor_features=True):
        super().__init__()
        self.neighbor_features = neighbor_features
        self.message = nn.Sequential(nn.Linear(2*dim+rbfs, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.attention = nn.Linear(dim, 1)
        self.update = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index, radial):
        source, target = edge_index
        neighbor = h[source] if self.neighbor_features else h[target]
        message = self.message(torch.cat([h[target], neighbor-h[target], radial], dim=-1))
        weight = softmax(self.attention(message).squeeze(-1), target, num_nodes=len(h))
        aggregate = h.new_zeros(h.shape).index_add_(0, target, message*weight[:, None])
        return self.norm(h+self.update(torch.cat([h, aggregate], dim=-1)))


class GeometryResidual(nn.Module):
    def __init__(self, dim, rbfs=8, layers=2, neighbor_features=True, initial_gate=.1):
        super().__init__()
        if rbfs < 2 or layers < 1:
            raise ValueError("At least two radial bases and one message layer required")
        self.register_buffer("centers", torch.linspace(0., 20., rbfs))
        self.width = 20./(rbfs-1)
        self.seed = nn.Sequential(nn.Linear(2*dim+5, dim), nn.SiLU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.layers = nn.ModuleList([DistanceMessage(dim, rbfs, neighbor_features) for _ in range(layers)])
        self.correction = nn.Linear(dim, dim, bias=False)
        self.residue_gate = nn.Parameter(torch.tensor(float(initial_gate)))

    def forward(self, residue, context, pos, edge_index):
        geometry, distance = native_geometry(pos, edge_index)
        radial = torch.exp(-((distance[:, None]-self.centers[None])/self.width).square())
        initial = self.seed(torch.cat([residue, context, geometry], dim=-1))
        h = initial
        for layer in self.layers:
            h = layer(h, edge_index, radial)
        return residue+self.residue_gate.tanh()*self.correction(h-initial)


class GeometrySurfaceModel(nn.Module):
    """Preserve the shared baseline, then refine its antigen residue features."""
    def __init__(self, encoder_class, variant="geometry_graph", dim=64, rbfs=8, layers=2, initial_gate=.1):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown geometry variant: {variant}")
        self.variant, self.dim = variant, dim
        self.base = SurfSurfaceModel(encoder_class, "baseline", dim=dim)
        self.refiner = None if variant == "baseline" else GeometryResidual(
            dim, rbfs, layers, variant == "geometry_graph", initial_gate)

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
        if self.refiner is not None:
            residue = self.refiner(residue, context, torch.cat(g["node_pos"]), g["edges"])
        node = base.fine_head(torch.cat([residue, context], dim=-1)).squeeze(-1)
        return [dict(node=piece, coarse=coarse[index], group_index=groups[index])
                for index, piece in enumerate(node.split(g["residue_sizes"]))]
