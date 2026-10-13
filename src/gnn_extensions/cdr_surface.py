"""Direct ALL-CDR-to-antigen-residue messages on the shared surface baseline.

The existing patch Encoder already exchanges partner information. This separate
fine-resolution path bypasses the sparse64point/8patch antibody bottleneck. It
does not diffuse antigen residues or replace their PLM latent representation.
Feature-only matching is inspired by Graph Matching Networks (Li et al.,2019),
not evidence of an epitope gain or a reproduction of that architecture.
"""
from __future__ import annotations

import torch
from torch import nn

from .asep_batch import _attend, _pad
from .asep_surface_models import SurfSurfaceModel
from .asep_surface_batch import _collate, _point_and_residue, _patches, _interpolate


VARIANTS = ("baseline", "cdr_pool", "cdr_attention")


class DirectCDRContext(nn.Module):
    """One directed complete bipartite feature-attention message per Ag node.

The pooled control repeats the mean Ab vector at every valid CDR node before
the exact same attention module. Parameter counts match, but query/key selection
is functionally inactive in that control; this is not equal effective capacity.
No coordinates or supervised cross-partner edges are accepted by this module.
"""
    def __init__(self, dim=64, heads=4, initial_gate=.1, individual_cdr=True):
        super().__init__()
        self.individual_cdr = individual_cdr
        self.query = nn.Linear(2*dim, dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.correction = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(initial_gate)))

    def forward(self, residue, context, cdr, sizes_g, sizes_b):
        query = self.query(torch.cat([residue, context], dim=-1))
        if not self.individual_cdr:
            cdr = torch.cat([piece.mean(0, keepdim=True).expand(len(piece), -1)
                             for piece in cdr.split(sizes_b)])
        q, valid_g = _pad(query, sizes_g)
        kv, valid_b = _pad(cdr, sizes_b)
        message = _attend(self.attention, q, kv, valid_g, valid_b)[valid_g]
        return context+self.gate.tanh()*self.correction(self.norm(message))


class CDRSurfaceModel(nn.Module):
    """Preserve patch attention/coarse/fine heads; add one gated CDR context."""
    def __init__(self, encoder_class, variant="cdr_attention", dim=64, heads=4, initial_gate=.1):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown CDR context variant: {variant}")
        self.variant = variant
        self.base = SurfSurfaceModel(encoder_class, "baseline", dim=dim)
        self.cdr = None if variant == "baseline" else DirectCDRContext(
            dim, heads, initial_gate, variant == "cdr_attention")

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
        point_b, residue_b = _point_and_residue(base, b, "b")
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
        if self.cdr is not None:
            context = self.cdr(residue, context, residue_b, g["residue_sizes"], b["residue_sizes"])
        node = base.fine_head(torch.cat([residue, context], dim=-1)).squeeze(-1)
        return [dict(node=piece, coarse=coarse[index], group_index=groups[index])
                for index, piece in enumerate(node.split(g["residue_sizes"]))]
