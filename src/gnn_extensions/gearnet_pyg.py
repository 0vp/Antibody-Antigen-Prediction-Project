"""Optional frozen GearNet-Edge port, preserving official state keys/equations.

Adapted from DeepGraphLearning/torchdrug (Apache-2.0), models/gearnet.py,
layers/conv.py and layers/geometry/graph.py. Graph neighborhoods are supplied
by an isolated official torch-cluster CPU backend, not approximated here.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing

AA = "GASPVTCILNDQKEMHFRYW"


def compact_record(record):
    """Match AlphaCarbonNode.subresidue: remove missing CA, compact sequence IDs."""
    sequence, backbone = record["sequence_g"], record["backbone_g"]
    selected = record["node_seqindex_g"]
    if backbone.shape != (len(sequence), 4, 3) or selected.ndim != 1 or not len(selected):
        raise ValueError("Aligned full sequence/backbone and selected node map required")
    if selected.min() < 0 or selected.max() >= len(sequence) or len(selected.unique()) != len(selected):
        raise ValueError("Selected full-sequence indices are invalid or duplicated")
    present = torch.isfinite(backbone[:, 1]).all(-1)
    if not present[selected].all():
        raise ValueError("Every selected node must have observed CA")
    full_positions = present.nonzero().flatten()
    inverse = torch.full((len(sequence),), -1, dtype=torch.long)
    inverse[full_positions] = torch.arange(len(full_positions))
    return dict(sequence="".join(sequence[i] for i in full_positions.tolist()),
                positions=backbone[present, 1].float(), full_seqindex=full_positions,
                selected_compact=inverse[selected])


class GearGraph:
    """Small single-graph facade containing only forward-required attributes."""

    def __init__(self, edge_list, num_node=None, num_nodes=None, num_edge=None,
                 num_edges=None, num_relation=None, node_position=None,
                 residue_type=None, node_feature=None, edge_feature=None,
                 offsets=None, meta_dict=None, view="residue", **kwargs):
        if num_nodes is None:
            num_nodes = torch.tensor([int(num_node)], device=edge_list.device)
        self.num_nodes = torch.as_tensor(num_nodes, device=edge_list.device).reshape(-1)
        self.num_node = int(self.num_nodes.sum())
        self.edge_list = edge_list.long()
        self.num_edge = len(edge_list)
        self.num_edges = torch.tensor([self.num_edge], device=edge_list.device) if num_edges is None else num_edges
        self.num_relation = num_relation
        self.node_position, self.residue_type = node_position, residue_type
        self.node_feature, self.edge_feature = node_feature, edge_feature
        self.edge_weight = torch.ones(self.num_edge, device=edge_list.device)
        self.device, self.batch_size = edge_list.device, 1
        self.num_cum_nodes = self.num_nodes.cumsum(0)
        self.node2graph = torch.zeros(self.num_node, dtype=torch.long, device=self.device)
        self.atom2graph = self.residue2graph = self.node2graph
        self.num_residue = self.num_node
        self.num_residues, self.num_cum_residues = self.num_nodes, self.num_cum_nodes
        self.atom2residue = torch.arange(self.num_node, device=self.device)
        self.chain_id = torch.zeros(self.num_node, dtype=torch.long, device=self.device)
        self._offsets = torch.zeros(self.num_edge, dtype=torch.long, device=self.device) if offsets is None else offsets
        self.meta_dict, self.view = {} if meta_dict is None else meta_dict, view
        self.data_dict = {k: v for k, v in dict(node_position=node_position,
                          residue_type=residue_type, node_feature=node_feature,
                          edge_feature=edge_feature).items() if v is not None}

    def data_by_meta(self, include=None):
        # GraphConstruction rebuilds edge features; other node fields survive.
        return {k: v for k, v in self.data_dict.items() if k != "edge_feature"}, {}

    def line_graph(self):
        node_in, node_out = self.edge_list.t()[:2]
        edge_index = torch.arange(self.num_edge, device=self.device)
        edge_in, edge_out = edge_index[node_out.argsort()], edge_index[node_in.argsort()]
        degree_in = node_in.bincount(minlength=self.num_node)
        degree_out = node_out.bincount(minlength=self.num_node)
        size = degree_out*degree_in
        starts = (size.cumsum(0)-size).repeat_interleave(size)
        local = torch.arange(size.sum(), device=self.device)-starts
        inner = degree_in.repeat_interleave(size)
        in_offset = (degree_out.cumsum(0)-degree_out).repeat_interleave(size)
        out_offset = (degree_in.cumsum(0)-degree_in).repeat_interleave(size)
        incoming = edge_in[torch.div(local, inner, rounding_mode="floor")+in_offset]
        outgoing = edge_out[local % inner+out_offset]
        return GearGraph(torch.stack((incoming, outgoing), -1), num_node=self.num_edge,
                         node_feature=self.edge_feature)


def spatial_line_graph(graph, bins=8):
    line = graph.line_graph()
    node_in, node_out = graph.edge_list[:, :2].t()
    edge_in, edge_out = line.edge_list.t()
    center = node_in[edge_out]
    first = graph.node_position[node_out[edge_out]]-graph.node_position[center]
    second = graph.node_position[node_in[edge_in]]-graph.node_position[center]
    angle = torch.atan2(torch.cross(first, second, dim=-1).norm(dim=-1), (first*second).sum(-1))
    relation = (angle/math.pi*bins).long().clamp(max=bins-1)
    return GearGraph(torch.cat((line.edge_list, relation[:, None]), -1), num_node=line.num_node,
                     num_relation=bins, node_feature=line.node_feature)


def build_graph(sequence, positions, radius_edges, knn_edges):
    """Official compact-resolved-CA graph; raw neighborhoods precede filtering.

    ``radius_edges`` and ``knn_edges`` must come from the official backend on
    these SAME ordered positions (r10/cap32, k10, no self). Neighbor caps and
    ties are intentionally not recreated with a different nearest-neighbor API.
    """
    count = len(sequence)
    if positions.shape != (count, 3) or not torch.isfinite(positions).all() or count == 0:
        raise ValueError("Finite aligned compact observed CA positions required")
    if any(a not in AA for a in sequence):
        raise ValueError("Observed noncanonical residues require an explicit policy")
    residue = torch.tensor([AA.index(a) for a in sequence], dtype=torch.long)
    pieces = []
    for delta in range(-2, 3):
        source = torch.arange(count)
        source = source[((source+delta) >= 0) & ((source+delta) < count)]
        pieces.append(torch.stack((source, source+delta, torch.full_like(source, delta+2)), -1))
    for relation, raw in ((5, radius_edges), (6, knn_edges)):
        if raw.ndim != 2 or raw.shape[0] != 2 or raw.dtype != torch.long:
            raise ValueError("Native source-to-target neighbor edges required")
        if raw.numel() and (raw.min() < 0 or raw.max() >= count):
            raise ValueError("Neighbor index outside compact antigen graph")
        source, target = raw
        keep = ((source-target).abs() >= 5) & ((positions[source]-positions[target]).norm(dim=-1) >= 1e-10)
        source, target = source[keep], target[keep]
        pieces.append(torch.stack((source, target, torch.full_like(source, relation)), -1))
    edges = torch.cat(pieces)
    # Match GraphConstruction's single-packed-graph edge ordering exactly.
    edges = edges[torch.zeros(len(edges), dtype=torch.long).argsort()]
    source, target, relation = edges.t()
    edge_feature = torch.cat((F.one_hot(residue[source], 20), F.one_hot(residue[target], 20),
        F.one_hot(relation, 7), F.one_hot((source-target).abs().clamp(max=10), 11),
        (positions[source]-positions[target]).norm(dim=-1)[:, None]), -1).float()
    node_feature = F.one_hot(residue, 21).float()
    return GearGraph(edges, num_node=count, num_relation=7, node_position=positions,
                     residue_type=residue, node_feature=node_feature, edge_feature=edge_feature)


class GeometricRelationalGraphConv(MessagePassing):
    """Relation-separated SUM aggregation, including the official self branch."""

    def __init__(self, input_dim, output_dim, num_relation, edge_input_dim=None,
                 batch_norm=True, activation="relu"):
        super().__init__(aggr="add", node_dim=0)
        if edge_input_dim is not None or activation != "relu":
            raise ValueError("Port supports the published mc_gearnet_edge configuration")
        self.input_dim, self.output_dim, self.num_relation = input_dim, output_dim, num_relation
        self.self_loop = nn.Linear(input_dim, output_dim)
        self.linear = nn.Linear(num_relation*input_dim, output_dim)
        self.batch_norm = nn.BatchNorm1d(output_dim) if batch_norm else None
        self.activation = F.relu

    def forward(self, graph, input):
        if graph.num_relation != self.num_relation or input.shape != (graph.num_node, self.input_dim):
            raise ValueError("Graph relation count or feature dimensions disagree")
        source, target, relation = graph.edge_list.t()
        target_relation = target*self.num_relation+relation
        adjacency = torch.sparse_coo_tensor(torch.stack((source, target_relation)), graph.edge_weight,
                    (graph.num_node, graph.num_node*self.num_relation))
        update = self.propagate(adjacency.t(), x=input,
                                size=(graph.num_node, graph.num_node*self.num_relation))
        output = self.linear(update.reshape(graph.num_node, -1))+self.self_loop(input)
        if self.batch_norm is not None:
            output = self.batch_norm(output)
        return self.activation(output)

    def message_and_aggregate(self, adj_t, x):
        # Genuine fused PyG message passing avoids materializing lineE x512.
        return torch.sparse.mm(adj_t, x)


class GearNetEdge(nn.Module):
    """Exact mc_gearnet_edge parameter layout; forward returns3072D residues."""

    def __init__(self):
        super().__init__()
        self.dims = [21]+[512]*6
        self.edge_dims = [59]+self.dims[:-1]
        self.layers = nn.ModuleList(GeometricRelationalGraphConv(a, b, 7) for a, b in zip(self.dims, self.dims[1:]))
        self.edge_layers = nn.ModuleList(GeometricRelationalGraphConv(a, b, 8) for a, b in zip(self.edge_dims, self.edge_dims[1:]))
        self.batch_norms = nn.ModuleList(nn.BatchNorm1d(512) for _ in range(6))

    def forward(self, graph, return_states=False):
        line = spatial_line_graph(graph)
        node, edge = graph.node_feature.float(), line.node_feature.float()
        hidden, states = [], []
        target_relation = graph.edge_list[:, 1]*7+graph.edge_list[:, 2]
        for layer, edge_layer, norm in zip(self.layers, self.edge_layers, self.batch_norms):
            updated = layer(graph, node)
            if updated.shape == node.shape:
                updated = updated+node
            edge = edge_layer(line, edge)
            accumulator = edge.new_zeros((graph.num_node*7, edge.shape[1]))
            accumulator.index_add_(0, target_relation, edge*graph.edge_weight[:, None])
            update = F.relu(layer.linear(accumulator.reshape(graph.num_node, -1)))
            node = norm(updated+update)
            hidden.append(node)
            if return_states:
                states.append((node, edge))
        result = torch.cat(hidden, -1)
        return (result, states) if return_states else result
