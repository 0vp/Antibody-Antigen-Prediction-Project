"""Auxiliary pair-distance learning while retaining the surface component.

The common author patch Encoder, dense head and geometry residual are unchanged.
An auxiliary head learns five CA-distance classes from inferred residue states.
It accepts no experimental cross-partner coordinates or distances at inference.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .asep_surface_batch import _collate, _point_and_residue, _patches, _interpolate
from .geometry_surface import GeometrySurfaceModel


class SurfaceDistanceModel(GeometrySurfaceModel):
    def __init__(self, encoder_class, variant="geometry_graph", dim=64, rbfs=8, layers=2, initial_gate=.1, pair_dim=16):
        super().__init__(encoder_class, variant, dim, rbfs, layers, initial_gate)
        self.pair_dim = pair_dim
        self.antibody_seed = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.LayerNorm(dim))
        self.distance_b = nn.Linear(dim, 5*pair_dim)
        self.distance_g = nn.Linear(dim, 5*pair_dim)
        self.distance_bias = nn.Parameter(torch.zeros(5))

    def forward_batch(self, samples):
        if not samples:
            return []
        for key in ("ag_surface", "ab_surface"):
            if len({len(sample[key]["patch_index"]) for sample in samples}) != 1:
                return [self.forward(sample) for sample in samples]
        base = self.base
        b, g = _collate(samples, "b"), _collate(samples, "g")
        point_b, residue_b = _point_and_residue(base, b, "b")
        point_g, residue_g = _point_and_residue(base, g, "g")
        patch_b, centers_b, _ = _patches(b, point_b, base.points_per_patch)
        patch_g, centers_g, groups = _patches(g, point_g, base.points_per_patch)
        distance_b, distance_g = torch.cdist(centers_b, centers_b), torch.cdist(centers_g, centers_g)
        for encoder in base.patch_encoder:
            next_g = encoder(patch_g, patch_b, distance_g)
            next_b = encoder(patch_b, patch_g, distance_b)
            patch_g, patch_b = next_g, next_b
        coarse = base.coarse_head(patch_g).squeeze(-1)
        context_g = _interpolate(g["node_pos"], centers_g, patch_g)
        if self.refiner is not None:
            residue_g = self.refiner(residue_g, context_g, torch.cat(g["node_pos"]), g["edges"])
        node = base.fine_head(torch.cat([residue_g, context_g], dim=-1)).squeeze(-1)
        output = [dict(node=piece, coarse=coarse[index], group_index=groups[index])
                  for index, piece in enumerate(node.split(g["residue_sizes"]))]
        if self.training:
            context_b = _interpolate(b["node_pos"], centers_b, patch_b)
            antibody = self.antibody_seed(torch.cat([residue_b, context_b], dim=-1))
            projected_b = self.distance_b(antibody).view(-1, 5, self.pair_dim).split(b["residue_sizes"])
            projected_g = self.distance_g(residue_g).view(-1, 5, self.pair_dim).split(g["residue_sizes"])
            for result, db, dg in zip(output, projected_b, projected_g):
                result["distance"] = torch.einsum("icd,jcd->ijc", db, dg)/math.sqrt(self.pair_dim)+self.distance_bias
        return output
