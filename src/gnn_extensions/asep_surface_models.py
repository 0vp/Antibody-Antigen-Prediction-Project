"""SurfFormer component transfer on approximate surfaces of curated AsEP pairs.

Every variant receives the same native surface scalars and frozen residue PLMs,
the author's original patch Encoder, and a dense residue prediction head. This
tests graph interventions closer to SurfBind, but neither dMaSIF nor generative
pretraining is reproduced here. Euclidean neighborhoods approximate geodesics.

Only independently constructed partner surfaces/graphs enter inference. Docked
cross-partner coordinates, contact edges and interface labels are never read.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv

from .residue_fusion import NodewiseMatchedUpdate, ResidueSurfaceFusion


SURFACE_VARIANTS = ("baseline", "graph_fusion", "fusion_mlp",
                    "coupled_graph", "coupled_capacity")


def patch_groups(surface: Mapping, points_per_patch: int = 12) -> Tensor:
    """Point indices used in each max-pooled patch, also usable for soft targets."""
    pos = surface["pos"]
    centers = pos[surface["patch_index"]]
    return torch.cdist(centers, pos).topk(min(points_per_patch, len(pos)), largest=False).indices


def interpolate_patches(node_pos: Tensor, centers: Tensor, patch_features: Tensor,
                        neighbors: int = 3) -> Tensor:
    """Three-neighbor inverse-squared-distance propagation within one partner."""
    distance, index = torch.cdist(node_pos, centers).topk(min(neighbors, len(centers)), largest=False)
    weights = distance.clamp_min(1e-6).pow(-2)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return (patch_features[index] * weights[..., None]).sum(dim=1)


class CoupledResidueRefinement(nn.Module):
    """Local updates interleaved with two-way feature-only partner attention.

    Both modes have identical trainable size. ``mlp`` replaces each GraphSAGE
    update with a nodewise update, retaining all attention and fusion layers.
    """

    def __init__(self, dim: int, heads: int = 4, layers: int = 2, mode: str = "graph"):
        super().__init__()
        if mode not in ("graph", "mlp"):
            raise ValueError("mode must be 'graph' or 'mlp'")
        self.mode, self.layers = mode, layers
        self.seed_b = nn.Sequential(nn.Linear(2*dim, dim), nn.LayerNorm(dim), nn.SiLU())
        self.seed_g = nn.Sequential(nn.Linear(2*dim, dim), nn.LayerNorm(dim), nn.SiLU())
        # Common attention is initialized before the mode-dependent updates.
        self.attention_b = nn.ModuleList([
            nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True) for _ in range(layers)
        ])
        self.attention_g = nn.ModuleList([
            nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True) for _ in range(layers)
        ])
        self.local_norm_b = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.local_norm_g = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.cross_norm_b = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.cross_norm_g = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        update = SAGEConv if mode == "graph" else NodewiseMatchedUpdate
        self.local_b = nn.ModuleList([update(dim, dim) if mode == "graph" else update(dim)
                                      for _ in range(layers)])
        self.local_g = nn.ModuleList([update(dim, dim) if mode == "graph" else update(dim)
                                      for _ in range(layers)])

    def forward(self, residue_b: Tensor, residue_g: Tensor,
                context_b: Tensor, context_g: Tensor,
                edge_index_b: Tensor, edge_index_g: Tensor) -> tuple[Tensor, Tensor]:
        b = self.seed_b(torch.cat([residue_b, context_b], dim=-1))
        g = self.seed_g(torch.cat([residue_g, context_g], dim=-1))
        for layer in range(self.layers):
            local_b = self.local_norm_b[layer](b + F.silu(self.local_b[layer](b, edge_index_b)))
            local_g = self.local_norm_g[layer](g + F.silu(self.local_g[layer](g, edge_index_g)))
            # Both directions read the same local states; no direction sees the
            # other's already updated state, and no cross-distance is available.
            cross_b = self.attention_b[layer](local_b[None], local_g[None], local_g[None],
                                              need_weights=False)[0][0]
            cross_g = self.attention_g[layer](local_g[None], local_b[None], local_b[None],
                                              need_weights=False)[0][0]
            b = self.cross_norm_b[layer](local_b + cross_b)
            g = self.cross_norm_g[layer](local_g + cross_g)
        return b, g


class SurfSurfaceModel(nn.Module):
    """Original patch attention plus a strong common PLM/dense residue decoder.

    Samples contain x_b[512], x_g[480], within-partner edges, node_pos_b/g and
    ab_surface/ag_surface dictionaries with pos, normal, x_native25[25], owner,
    and patch_index. Surface and residue positions share a frame ONLY within
    their own partner. All supervision belongs outside this model.

    ``graph_fusion`` adds bidirectional residue/surface incidence communication
    and max-aggregating residue GraphSAGE updates; ``fusion_mlp`` has the same
    count without edges. Gates start at 0.5 for from-scratch training; set
    fusion_identity_init=True to insert the hook with unchanged predictions.
    ``coupled_graph`` locally refines binder-conditioned residue representations;
    ``coupled_capacity`` keeps the same two-way attention with nodewise updates.
    """

    def __init__(self, encoder_class, variant: str = "baseline", dim: int = 32,
                 heads: int = 4, points_per_patch: int = 12, patch_layers: int = 1,
                 fusion_identity_init: bool = False):
        super().__init__()
        if variant not in SURFACE_VARIANTS:
            raise ValueError(f"Unknown surface variant: {variant!r}")
        if dim % heads or min(dim, points_per_patch, patch_layers) <= 0:
            raise ValueError("Positive widths/counts and dim divisible by heads are required")
        self.variant, self.dim = variant, dim
        self.points_per_patch = points_per_patch

        # Common modules first: same seed gives identical baseline parameters.
        self.point_b = nn.Sequential(nn.Linear(25+512, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.point_g = nn.Sequential(nn.Linear(25+480, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.residue_b = nn.Sequential(nn.Linear(512, dim), nn.LayerNorm(dim), nn.SiLU())
        self.residue_g = nn.Sequential(nn.Linear(480, dim), nn.LayerNorm(dim), nn.SiLU())
        self.patch_encoder = nn.ModuleList([
            encoder_class(dim, dim, heads, 0., partner="surface") for _ in range(patch_layers)
        ])
        self.coarse_head = nn.Sequential(nn.Linear(dim, dim//2), nn.ReLU(), nn.Linear(dim//2, 1))
        self.fine_head = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Linear(dim, 1))
        self.contact_b = nn.Linear(dim, dim, bias=False)
        self.contact_g = nn.Linear(dim, dim, bias=False)
        self.contact_bias = nn.Parameter(torch.zeros(()))

        self.fusion_b = self.fusion_g = self.coupled = None
        if variant in ("graph_fusion", "fusion_mlp"):
            mode = "graph" if variant == "graph_fusion" else "mlp"
            # From-scratch training starts both graph and MLP branches open.
            # A zero gate remains available when inserting into a pretrained net.
            self.fusion_b = ResidueSurfaceFusion(dim, 512, dim, layers=2, mode=mode,
                                                identity_init=fusion_identity_init, aggregation='max')
            self.fusion_g = ResidueSurfaceFusion(dim, 480, dim, layers=2, mode=mode,
                                                identity_init=fusion_identity_init, aggregation='max')
        elif variant in ("coupled_graph", "coupled_capacity"):
            mode = "graph" if variant == "coupled_graph" else "mlp"
            self.coupled = CoupledResidueRefinement(dim, heads, layers=2, mode=mode)

    def _point_features(self, surface: Mapping, residue_features: Tensor,
                        point_encoder: nn.Module) -> Tensor:
        return point_encoder(torch.cat([surface["x_native25"], residue_features[surface["owner"]]], dim=-1))

    def _pool_patches(self, surface: Mapping, point_features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        group_index = patch_groups(surface, self.points_per_patch)
        centers = surface["pos"][surface["patch_index"]]
        return point_features[group_index].max(dim=1).values, centers, group_index

    def forward(self, sample: Mapping) -> dict[str, Tensor]:
        # Deliberately enumerate inputs; labels, true contact edges and PDB IDs
        # have no role in forward, even when a caller passes the whole sample.
        sb, sg = sample["ab_surface"], sample["ag_surface"]
        xb, xg = sample["x_b"], sample["x_g"]
        edge_b, edge_g = sample["edge_index_b"], sample["edge_index_g"]
        point_b = self._point_features(sb, xb, self.point_b)
        point_g = self._point_features(sg, xg, self.point_g)
        residue_b, residue_g = self.residue_b(xb), self.residue_g(xg)

        if self.fusion_b is not None:
            fused_b = self.fusion_b(point_b, xb, sb["owner"], edge_b)
            fused_g = self.fusion_g(point_g, xg, sg["owner"], edge_g)
            point_b, point_g = fused_b["point"], fused_g["point"]
            # Dense residue context bypasses sparse patch pooling. Setting the
            # shared gate to zero preserves coarse and fine baseline predictions.
            residue_b = residue_b + self.fusion_b.point_gate.tanh() * (fused_b["residue"] - residue_b)
            residue_g = residue_g + self.fusion_g.point_gate.tanh() * (fused_g["residue"] - residue_g)

        patch_b, centers_b, _ = self._pool_patches(sb, point_b)
        patch_g, centers_g, group_g = self._pool_patches(sg, point_g)
        distance_b = torch.cdist(centers_b, centers_b)[None]
        distance_g = torch.cdist(centers_g, centers_g)[None]
        for encoder in self.patch_encoder:
            # Each invocation is the unmodified original attention implementation.
            # Both partner updates use the same pre-update patches.
            next_g = encoder(patch_g[None], patch_b[None], distance_g)[0]
            next_b = encoder(patch_b[None], patch_g[None], distance_b)[0]
            patch_g, patch_b = next_g, next_b

        coarse = self.coarse_head(patch_g).squeeze(-1)
        context_g = interpolate_patches(sample["node_pos_g"], centers_g, patch_g)
        context_b = interpolate_patches(sample["node_pos_b"], centers_b, patch_b)
        if self.coupled is not None:
            residue_b, residue_g = self.coupled(residue_b, residue_g, context_b, context_g, edge_b, edge_g)
        node = self.fine_head(torch.cat([residue_g, context_g], dim=-1)).squeeze(-1)
        contact = self.contact_b(residue_b) @ self.contact_g(residue_g).T / math.sqrt(self.dim)
        contact = contact + self.contact_bias
        return {"node": node, "coarse": coarse, "contact": contact, "group_index": group_g}

