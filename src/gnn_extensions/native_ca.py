"""Label-free native CA descriptors and a compact paired-residue diagnostic.

This is a deliberately bounded feature-modality experiment, not EpiFormer's
105-dimensional backbone representation or a reproduction of SurfBind. Every
geometry statistic uses one partner at a time, so independently rotating or
translating the partners cannot reveal their experimental binding pose.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv

from .asep_batch import _attend, _pad
from .residue_fusion import NodewiseMatchedUpdate

NATIVE_DIM = 45
VARIANTS = ("plm_graph", "native_graph", "hybrid_graph", "native_control")


@torch.no_grad()
def native_ca_features(sample: Mapping, partner: str) -> torch.Tensor:
    """Return 45 invariant scalars; no supervision or other partner is read.

    AA20; radius2; graph degree/distance5; CA nearest-neighbor/density8;
    sampled-surface ownership, distance, normal and point-density statistics10.
    Distances refer to the *selected* nodes, not a complete protein backbone.
    Missing sampled points are zero-filled with an explicit presence indicator.
    """
    if partner not in ("b", "g"):
        raise ValueError("partner must be b or g")
    pos = sample[f"node_pos_{partner}"]
    aa = sample[f"onehot_{partner}"]
    edge = sample[f"edge_index_{partner}"]
    surface = sample["ab_surface" if partner == "b" else "ag_surface"]
    n = len(pos)
    if n < 1 or pos.shape != (n, 3) or aa.shape != (n, 20):
        raise ValueError("Nonempty aligned CA coordinates and AA20 required")
    if edge.dtype != torch.long or edge.ndim != 2 or edge.shape[0] != 2:
        raise ValueError("Within-partner edges must be 2-by-E long")
    if edge.numel() and (edge.min() < 0 or edge.max() >= n):
        raise ValueError("Edge leaves its partner")
    centered = pos-pos.mean(0)
    radius = centered.norm(dim=-1)
    rg = radius.square().mean().sqrt().clamp_min(1e-6)
    radial = centered/radius.clamp_min(1e-6)[:, None]
    radius_features = torch.stack([radius/20., radius/rg], -1)

    source, target = edge
    lengths = (pos[source]-pos[target]).norm(dim=-1)
    degree = torch.bincount(target, minlength=n).to(pos.dtype)
    total = pos.new_zeros(n).index_add_(0, target, lengths)
    total2 = pos.new_zeros(n).index_add_(0, target, lengths.square())
    mean = total/degree.clamp_min(1)
    std = (total2/degree.clamp_min(1)-mean.square()).clamp_min(0).sqrt()
    low = pos.new_full((n,), float("inf"))
    high = pos.new_zeros(n)
    low.scatter_reduce_(0, target, lengths, reduce="amin", include_self=True)
    high.scatter_reduce_(0, target, lengths, reduce="amax", include_self=True)
    low = torch.where(degree > 0, low, 0.)
    graph_features = torch.stack([degree.log1p()/3., mean/10., std/10., low/10., high/10.], -1)

    distances = torch.cdist(pos, pos)
    distances.fill_diagonal_(float("inf"))
    if n > 1:
        nearest = distances.topk(min(8, n-1), largest=False).values
        knn = torch.stack([nearest.mean(-1), nearest.std(-1, unbiased=False),
                           nearest.min(-1).values, nearest.max(-1).values,
                           nearest[:, -1]], -1)/10.
    else:
        knn = pos.new_zeros(n, 5)
    density = torch.stack([(distances < cutoff).sum(-1).to(pos.dtype).log1p()/4.
                           for cutoff in (6., 10., 14.)], -1)

    owner = surface["owner"]
    points, normals, point_features = surface["pos"], surface["normal"], surface["x_native25"]
    if owner.dtype != torch.long or owner.shape != (len(points),):
        raise ValueError("One long owner ID per point required")
    if owner.numel() and (owner.min() < 0 or owner.max() >= n):
        raise ValueError("Point owner leaves its partner")
    if points.shape != normals.shape or points.shape[-1] != 3 or point_features.shape != (len(points), 25):
        raise ValueError("Aligned native25 surface points and normals required")
    count = torch.bincount(owner, minlength=n).to(pos.dtype)
    denominator = count.clamp_min(1)[:, None]
    displacement = (points-pos[owner]).norm(dim=-1)
    scalars = torch.cat([displacement[:, None], displacement.square()[:, None],
                         (normals*radial[owner]).sum(-1, keepdim=True),
                         point_features[:, -4:]], -1)
    pooled = pos.new_zeros(n, 7).index_add_(0, owner, scalars)/denominator
    normal_mean = pos.new_zeros(n, 3).index_add_(0, owner, normals)/denominator
    point_std = (pooled[:, 1]-pooled[:, 0].square()).clamp_min(0).sqrt()
    surface_features = torch.cat([
        count.log1p()[:, None]/3., (count > 0).to(pos.dtype)[:, None],
        pooled[:, :1]/10., point_std[:, None]/10., normal_mean.norm(dim=-1, keepdim=True),
        pooled[:, 2:3], pooled[:, 3:]/10.], -1)
    result = torch.cat([aa, radius_features, graph_features, knn, density, surface_features], -1)
    if result.shape != (n, NATIVE_DIM) or not torch.isfinite(result).all():
        raise ValueError("Native features must be finite and aligned")
    return result


class NativeCAPairModel(nn.Module):
    """Two paired residual layers; feature modalities share the latent model.

    ``native_control`` substitutes exactly parameter-matched nodewise updates
    for GraphSAGE. It retains bidirectional partner feature attention. Native
    and PLM input projection counts differ and must be reported, not hidden.
    """
    def __init__(self, variant="native_graph", dim=64, layers=2, heads=4):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown modality variant {variant}")
        if layers < 1 or dim % heads:
            raise ValueError("Positive layers and attention-divisible width required")
        self.variant, self.dim, self.layers = variant, dim, layers
        self.plm = nn.ModuleDict()
        self.native = nn.ModuleDict()
        for partner, input_dim in (("b", 512), ("g", 480)):
            if variant in ("plm_graph", "hybrid_graph"):
                self.plm[partner] = nn.Sequential(nn.Linear(input_dim, dim), nn.LayerNorm(dim), nn.SiLU())
            if variant != "plm_graph":
                self.native[partner] = nn.Sequential(nn.Linear(NATIVE_DIM, dim), nn.LayerNorm(dim), nn.SiLU())
        update = NodewiseMatchedUpdate if variant == "native_control" else SAGEConv
        self.local_b = nn.ModuleList([update(dim) if variant == "native_control" else update(dim, dim) for _ in range(layers)])
        self.local_g = nn.ModuleList([update(dim) if variant == "native_control" else update(dim, dim) for _ in range(layers)])
        self.local_norm_b = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.local_norm_g = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.attention_b = nn.ModuleList([nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(layers)])
        self.attention_g = nn.ModuleList([nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(layers)])
        self.context_norm_b = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.context_norm_g = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.final_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.final_norm = nn.LayerNorm(dim)
        self.node_head = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1))

    def _project(self, samples, partner):
        pieces = []
        for sample in samples:
            x = []
            if partner in self.plm:
                x.append(self.plm[partner](sample[f"x_{partner}"]))
            if partner in self.native:
                native = sample.get(f"native_ca_{partner}")
                if native is None:
                    native = native_ca_features(sample, partner)
                x.append(self.native[partner](native))
            pieces.append(sum(x)/math.sqrt(len(x)))
        return torch.cat(pieces), [len(piece) for piece in pieces]

    def forward_batch(self, samples: Sequence[Mapping]):
        if not samples:
            return []
        b, sizes_b = self._project(samples, "b")
        g, sizes_g = self._project(samples, "g")
        edges = {}
        for partner, sizes in (("b", sizes_b), ("g", sizes_g)):
            pieces, offset = [], 0
            for sample, size in zip(samples, sizes):
                edge = sample[f"edge_index_{partner}"]
                if edge.numel() and (edge.min() < 0 or edge.max() >= size):
                    raise ValueError("Graph edge leaves its sample")
                pieces.append(edge+offset)
                offset += size
            edges[partner] = torch.cat(pieces, dim=1)
        for layer in range(self.layers):
            b_local = self.local_norm_b[layer](b+F.silu(self.local_b[layer](b, edges["b"])))
            g_local = self.local_norm_g[layer](g+F.silu(self.local_g[layer](g, edges["g"])))
            pb, vb = _pad(b_local, sizes_b)
            pg, vg = _pad(g_local, sizes_g)
            b = self.context_norm_b[layer](b_local+_attend(self.attention_b[layer], pb, pg, vb, vg)[vb])
            g = self.context_norm_g[layer](g_local+_attend(self.attention_g[layer], pg, pb, vg, vb)[vg])
        pb, vb = _pad(b, sizes_b)
        pg, vg = _pad(g, sizes_g)
        g = self.final_norm(g+_attend(self.final_attention, pg, pb, vg, vb)[vg])
        nodes = self.node_head(g).squeeze(-1).split(sizes_g)
        return [{"node": node} for node in nodes]

    def forward(self, sample):
        return self.forward_batch([sample])[0]
