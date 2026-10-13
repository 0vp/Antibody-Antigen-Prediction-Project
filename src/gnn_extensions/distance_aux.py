"""Training-only native CA-distance supervision on a paired feature encoder.

EpiFormer (2026 preprint, auxiliary-target ablations) motivates testing whether
hard binding labels discard useful near-interface geometry. This adaptation
predicts five CA-distance bins from feature embeddings; bound cross-protein
coordinates and true distances are never accepted as model inputs. CA-bin
targets and the existing any-heavy-atom contact labels are distinct definitions.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .asep_batch import _attend, _pad
from .native_ca import NativeCAPairModel


class NativeCADistanceModel(NativeCAPairModel):
    """Same node architecture with an auxiliary bilinear five-class pair head.

    The w=0 control instantiates the identical head and simply omits its training
    objective. The unused head is intentional, not evidence of a capacity gain.
    """
    def __init__(self, variant="hybrid_graph", dim=64, layers=2, heads=4):
        super().__init__(variant, dim, layers, heads)
        self.distance_b = nn.Linear(dim, 5*dim)
        self.distance_g = nn.Linear(dim, 5*dim)
        self.distance_bias = nn.Parameter(torch.zeros(5))

    def forward_batch(self, samples):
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
        projected_b = self.distance_b(b).view(-1, 5, self.dim).split(sizes_b)
        projected_g = self.distance_g(g).view(-1, 5, self.dim).split(sizes_g)
        return [{"node": node, "distance": torch.einsum("icd,jcd->ijc", db, dg)/math.sqrt(self.dim)+self.distance_bias}
                for node, db, dg in zip(nodes, projected_b, projected_g)]


def balanced_distance_loss(logits, target):
    """Average CE equally over bins *present in this training complex*.

    No validation/test class frequencies or labels enter the weighting. The
    equal-bin mean prevents numerous far-away pairs from dominating the loss.
    """
    if logits.ndim != 3 or logits.shape[-1] != 5 or target.shape != logits.shape[:2]:
        raise ValueError("Distance logits and targets must align as Nb-by-Ng-by-5")
    if target.dtype not in (torch.uint8, torch.int64):
        raise ValueError("Distance target must contain integer class IDs")
    target = target.long().reshape(-1)
    if not target.numel() or target.min() < 0 or target.max() > 4:
        raise ValueError("Distance classes must be nonempty and in [0,4]")
    losses = F.cross_entropy(logits.reshape(-1, 5), target, reduction="none")
    counts = torch.bincount(target, minlength=5)
    totals = losses.new_zeros(5).scatter_add_(0, target, losses)
    return (totals[counts > 0]/counts[counts > 0]).mean()
