"""Sequence-relation-aware distance messages on the common surface baseline.

Three learned message functions distinguish full-SEQRES gaps one/two from
nonlocal spatial contacts. This is a compact GearNet/EpiFormer-inspired
adaptation, without additional labels, cross-partner distances or new edges.
The control has identical parameters and geometric/sequence inputs, but each
edge substitutes its target feature for the neighboring source feature.
"""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch_geometric.utils import softmax

from .geometry_surface import DistanceMessage, GeometryResidual, GeometrySurfaceModel, native_geometry
from .asep_surface_batch import _collate, _point_and_residue, _patches, _interpolate
from .sequence_annotations import sequence_relations


VARIANTS = ("baseline", "relation_control", "relation_graph")


class RelationDistanceMessage(nn.Module):
    """Separate message banks, initialized to one common distance message."""
    def __init__(self, common: DistanceMessage):
        super().__init__()
        self.neighbor_features = common.neighbor_features
        self.messages = nn.ModuleList([copy.deepcopy(common.message) for _ in range(3)])
        self.attention = copy.deepcopy(common.attention)
        self.update = copy.deepcopy(common.update)
        self.norm = copy.deepcopy(common.norm)

    def forward(self, h, edge_index, radial, relation):
        source, target = edge_index
        if relation.shape != source.shape or relation.dtype != torch.long:
            raise ValueError("One integer sequence relation required per graph edge")
        if torch.any((relation < 0) | (relation > 2)):
            raise ValueError("Sequence relation must be spatial0, gap1 or gap2")
        neighbor = h[source] if self.neighbor_features else h[target]
        edge_features = torch.cat([h[target], neighbor-h[target], radial], dim=-1)
        message = h.new_zeros((len(source), h.shape[-1]))
        for index, module in enumerate(self.messages):
            indices = torch.where(relation == index)[0]
            message = message.index_copy(0, indices, module(edge_features[indices]))
        weight = softmax(self.attention(message).squeeze(-1), target, num_nodes=len(h))
        aggregate = h.new_zeros(h.shape).index_add_(0, target, message*weight[:, None])
        return self.norm(h+self.update(torch.cat([h, aggregate], dim=-1)))


class RelationGeometryResidual(nn.Module):
    def __init__(self, common: GeometryResidual):
        super().__init__()
        self.register_buffer("centers", common.centers.clone())
        self.width = common.width
        self.seed = copy.deepcopy(common.seed)
        self.layers = nn.ModuleList([RelationDistanceMessage(layer) for layer in common.layers])
        self.correction = copy.deepcopy(common.correction)
        self.residue_gate = nn.Parameter(common.residue_gate.detach().clone())

    def forward(self, residue, context, pos, edge_index, relation):
        geometry, distance = native_geometry(pos, edge_index)
        radial = torch.exp(-((distance[:, None]-self.centers[None])/self.width).square())
        initial = self.seed(torch.cat([residue, context, geometry], dim=-1))
        h = initial
        for layer in self.layers:
            h = layer(h, edge_index, radial, relation)
        return residue+self.residue_gate.tanh()*self.correction(h-initial)


class RelationSurfaceModel(GeometrySurfaceModel):
    """Only the fine-resolution residual distinguishes sequence edge types."""
    def __init__(self, encoder_class, variant="relation_graph", dim=64, rbfs=8, layers=2, initial_gate=.1):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown relation variant: {variant}")
        mapped = {"baseline": "baseline", "relation_control": "geometry_control", "relation_graph": "geometry_graph"}
        super().__init__(encoder_class, mapped[variant], dim, rbfs, layers, initial_gate)
        self.variant = variant
        if self.refiner is not None:
            self.refiner = RelationGeometryResidual(self.refiner)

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
            for sample in samples:
                if any(sample[key].shape != (len(sample["x_g"]),) or sample[key].dtype != torch.long
                       for key in ("seqpos_g", "chain_g")):
                    raise ValueError("Sequence metadata must align with curated antigen nodes")
            positions = torch.cat([sample["seqpos_g"] for sample in samples])
            chains = torch.cat([sample["chain_g"] for sample in samples])
            relation = sequence_relations(positions, chains, g["edges"])
            residue = self.refiner(residue, context, torch.cat(g["node_pos"]), g["edges"], relation)
        node = base.fine_head(torch.cat([residue, context], dim=-1)).squeeze(-1)
        return [dict(node=piece, coarse=coarse[index], group_index=groups[index])
                for index, piece in enumerate(node.split(g["residue_sizes"]))]
