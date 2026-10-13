"""Dense native geometry descriptors on the shared surface/PLM baseline.

Unlike neighboring-PLM diffusion, this branch summarizes own-partner shape,
packing and sampled-surface geometry at every antigen residue. The common
author patch Encoder and coarse/fine heads stay unchanged. Native45 comprises
AA20 and 25 invariant CA/graph/sampled-surface descriptors, not full backbone
frames, SASA or the EpiFormer105 representation.
"""
from __future__ import annotations

import torch
from torch import nn

from .asep_surface_batch import _collate, _point_and_residue, _patches, _interpolate
from .geometry_surface import GeometrySurfaceModel
from .native_ca import NATIVE_DIM, native_ca_features


VARIANTS = ("baseline", "geometry_control", "native_capacity", "native_geometry", "native_hybrid")
CAPACITY_PROJECTION_SEED = 48045


class NativeDenseRefinement(nn.Module):
    """Same active modules for native and existing-feature capacity controls."""
    def __init__(self, dim, initial_gate=.1):
        super().__init__()
        self.native = nn.Sequential(nn.Linear(NATIVE_DIM, dim), nn.LayerNorm(dim), nn.SiLU())
        self.correction = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Linear(dim, dim, bias=False))
        self.residue_gate = nn.Parameter(torch.tensor(float(initial_gate)))
        # A private generator leaves shared model initialization untouched.
        # Reduced QR supplies45 unit-norm orthogonal columns; no fitting/data
        # statistics are involved. This adds no trainable capacity or geometry.
        generator = torch.Generator().manual_seed(CAPACITY_PROJECTION_SEED)
        basis, _ = torch.linalg.qr(torch.randn(480, NATIVE_DIM, generator=generator), mode="reduced")
        self.register_buffer("capacity_basis", basis)

    def forward(self, residue, context, descriptor, variant):
        state = self.native(descriptor)
        if variant in ("native_hybrid", "native_capacity"):
            state = state+residue
        correction = self.correction(torch.cat([state, context], dim=-1))
        return residue+self.residue_gate.tanh()*correction


class NativeSurfaceModel(GeometrySurfaceModel):
    """All variants retain the raw shared PLM fine path and surface attention.

    ``native_geometry`` means that the *new branch* reads native45, without
    adding the raw shared PLM latent to its state. The common fine path and
    binder-conditioned patch context still use PLMs. ``native_hybrid`` adds the
    shared own-residue PLM latent inside that same branch, at identical capacity.
    ``native_capacity`` has identical active learned modules to hybrid, but
    projects only existing antigen PLMs into45 fixed dimensions instead of
    introducing native geometry. Geometry-only does not mean PLMs were removed
    from the model, or that AA20 chemistry was excluded from native45.
    """
    def __init__(self, encoder_class, variant="native_hybrid", dim=64, initial_gate=.1):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown native surface variant: {variant}")
        mapped = "geometry_control" if variant == "geometry_control" else "baseline"
        super().__init__(encoder_class, mapped, dim=dim, initial_gate=initial_gate)
        self.variant = variant
        self.native_refiner = NativeDenseRefinement(dim, initial_gate) if variant.startswith("native_") else None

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
        if self.native_refiner is not None:
            if self.variant == "native_capacity":
                descriptor = g["x"]@self.native_refiner.capacity_basis
            else:
                values = []
                for sample in samples:
                    value = sample.get("native_ca_g")
                    if value is None:
                        value = native_ca_features(sample, "g")
                    if value.shape != (len(sample["x_g"]), NATIVE_DIM) or not torch.isfinite(value).all():
                        raise ValueError("Native45 must be finite and align with antigen nodes")
                    values.append(value)
                descriptor = torch.cat(values)
            residue = self.native_refiner(residue, context, descriptor, self.variant)
        node = base.fine_head(torch.cat([residue, context], dim=-1)).squeeze(-1)
        return [dict(node=piece, coarse=coarse[index], group_index=groups[index])
                for index, piece in enumerate(node.split(g["residue_sizes"]))]
