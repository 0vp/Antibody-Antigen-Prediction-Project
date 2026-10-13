"""Small prediction-space graph filters for adaptive boundary preservation.

GPR-GNN (Chien et al., ICLR2021) motivates signed polynomial mixing; FAGCN
(Bo et al., AAAI2021) motivates locally signed edge gates. These scalar-logit
residual adaptations are not reproductions of either full feature encoder.
Only own-antigen graphs/CA lengths and predicted logits are accepted.
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

from .asep_surface_models import SurfSurfaceModel
from .asep_surface_batch import forward_surface_batch

VARIANTS = ("baseline", "gpr", "gpr_permuted", "fag", "fag_permuted")


def _check(scores, edges):
    if scores.ndim != 1 or not scores.numel() or not scores.is_floating_point():
        raise ValueError("Nonempty floating node logits required")
    if edges.dtype != torch.long or edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("Edges must be a 2-by-E long tensor")
    if edges.device != scores.device:
        raise ValueError("Scores and edges must share a device")
    if edges.numel() and (edges.min() < 0 or edges.max() >= len(scores)):
        raise ValueError("Graph edges must stay within their own protein")


def degree_matched_permutation(edges, nodes, identifier):
    """Deterministically permute IDs within exact(in,out)degree classes.

    Relabeling both edge endpoints preserves each node's incoming/outgoing
    degree, edge count and unlabeled topology. It destroys residue association
    when degree classes permit movement; uniqueness/automorphisms can weaken it.
    No supervision or prediction influences this permutation.
    """
    if edges.dtype != torch.long or edges.shape[0] != 2 or nodes < 1:
        raise ValueError("Nonempty graph with long edges required")
    incoming = torch.bincount(edges[1], minlength=nodes)
    outgoing = torch.bincount(edges[0], minlength=nodes)
    classes = {}
    for index, key in enumerate(zip(incoming.tolist(), outgoing.tolist())):
        classes.setdefault(key, []).append(index)
    seed = int(hashlib.sha256(str(identifier).encode()).hexdigest()[:8], 16)
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.arange(nodes, device=edges.device)
    for key in sorted(classes):
        members = torch.tensor(classes[key], device=edges.device)
        order = torch.randperm(len(members), generator=generator).to(edges.device)
        permutation[members] = members[order]
    return permutation


class SignedPolynomial(nn.Module):
    """z + mean_k tanh(a_k)*(P**k z-z), with self-loop row-normalized P."""
    def __init__(self, order=3):
        super().__init__()
        if order < 1:
            raise ValueError("Positive polynomial order required")
        self.order = order
        self.raw = nn.Parameter(torch.zeros(order))

    def forward(self, scores, edges):
        _check(scores, edges)
        source, target = edges
        degree = torch.bincount(target, minlength=len(scores)).to(scores.dtype)+1.
        current, residual = scores, torch.zeros_like(scores)
        for coefficient in self.raw.tanh()/self.order:
            neighbors = scores.new_zeros(scores.shape).index_add_(0, target, current[source])
            current = (current+neighbors)/degree
            residual = residual+coefficient*(current-scores)
        return scores+residual


class AdaptiveSignedEdges(nn.Module):
    """Zero-start signed neighbor differences, gated by logits and own CA length."""
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(4, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def coefficients(self, scores, edges, lengths):
        _check(scores, edges)
        if lengths.shape != (edges.shape[1],) or lengths.device != scores.device:
            raise ValueError("One own-partner CA length per edge required")
        source, target = edges
        bounded = torch.tanh(scores/4.)
        features = torch.stack([bounded[target], bounded[source],
                                (bounded[source]-bounded[target]).abs(), lengths/10.], -1)
        return self.gate(features).squeeze(-1).tanh()

    def forward(self, scores, edges, lengths):
        gate = self.coefficients(scores, edges, lengths)
        source, target = edges
        message = gate*(scores[source]-scores[target])
        count = torch.bincount(target, minlength=len(scores)).to(scores.dtype).clamp_min(1.)
        return scores+.5*scores.new_zeros(scores.shape).index_add_(0, target, message)/count


class SignedSurfaceModel(nn.Module):
    """Unchanged surface baseline, followed by a scalar-logit graph residual.

    Permuted FAG carries each original CA length with its relabeled edge. The
    length multiset remains identical while prediction/geometry association is
    broken. These controls are not new physically plausible contact graphs.
    """
    def __init__(self, encoder_class, variant="gpr", dim=64, order=3):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown signed filter variant {variant}")
        self.variant, self.dim = variant, dim
        self.base = SurfSurfaceModel(encoder_class, "baseline", dim=dim)
        self.filter = (None if variant == "baseline" else SignedPolynomial(order)
                       if variant.startswith("gpr") else AdaptiveSignedEdges())

    def forward(self, sample):
        return self.forward_batch([sample])[0]

    def forward_batch(self, samples):
        outputs = forward_surface_batch(self.base, samples)
        if self.filter is None:
            return outputs
        for sample, output in zip(samples, outputs):
            original = sample["edge_index_g"]
            edges = original
            if self.variant.endswith("_permuted"):
                permutation = sample["signed_filter_permutation_g"]
                if (permutation.dtype != torch.long or permutation.shape != (len(output["node"]),)
                        or not torch.equal(permutation.sort().values, torch.arange(len(permutation), device=permutation.device))):
                    raise ValueError("Control requires a valid fixed residue permutation")
                edges = permutation[original]
            if self.variant.startswith("gpr"):
                output["node"] = self.filter(output["node"], edges)
            else:
                pos = sample["node_pos_g"]
                lengths = (pos[original[0]]-pos[original[1]]).norm(dim=-1)
                output["node"] = self.filter(output["node"], edges, lengths)
        return outputs
