"""Optional PyG implementation of the frozen ProteinMPNN backbone encoder.

This is a port of the official EncLayer, not another trained representation.
It keeps directed k-nearest-neighbor edges, edge-state updates, masked sums/30,
and the exact [target, edge, source] concatenation order. Existing extraction
and experiment modules intentionally continue to use the official encoder.
"""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch_geometric.nn import MessagePassing


class PyGEncLayer(MessagePassing):
    """One official encoder layer expressed as PyG node/edge message passing."""

    def __init__(self, reference):
        # Preserve official fixed-k reduction order. Generic scatter_add is
        # mathematically equivalent but changes float32 edge states by ~3e-5.
        super().__init__(aggr=None, flow="source_to_target", node_dim=0)
        self.num_hidden = reference.num_hidden
        self.num_in = reference.num_in
        self.scale = reference.scale
        for name in ("dropout1", "dropout2", "dropout3", "norm1", "norm2", "norm3",
                     "W1", "W2", "W3", "W11", "W12", "W13", "act", "dense"):
            setattr(self, name, copy.deepcopy(getattr(reference, name)))
        self.train(reference.training)

    def forward(self, h_V, h_E, E_idx, mask_V=None, mask_attend=None):
        if h_V.ndim != 3 or h_E.ndim != 4 or E_idx.shape != h_E.shape[:3]:
            raise ValueError("Packed [B,N,H], [B,N,K,H] and [B,N,K] states required")
        batch, nodes, hidden = h_V.shape
        if h_E.shape[:2] != (batch, nodes) or hidden != self.num_hidden:
            raise ValueError("Node/edge hidden dimensions disagree")
        if E_idx.dtype != torch.long or (E_idx < 0).any() or (E_idx >= nodes).any():
            raise ValueError("Neighbor indices must address nodes within each graph")
        neighbors = E_idx.shape[-1]
        offsets = torch.arange(batch, device=E_idx.device)[:, None, None]*nodes
        source = (E_idx+offsets).reshape(-1)
        target = torch.arange(batch*nodes, device=E_idx.device).repeat_interleave(neighbors)
        edge_index = torch.stack((source, target))
        flat_nodes, flat_edges = h_V.reshape(-1, hidden), h_E.reshape(-1, h_E.shape[-1])
        attend = None if mask_attend is None else mask_attend.reshape(-1)
        update = self.propagate(edge_index, h=flat_nodes, edge_attr=flat_edges,
                                attend=attend, neighbors=neighbors,
                                size=(batch*nodes, batch*nodes))/self.scale
        flat_nodes = self.norm1(flat_nodes+self.dropout1(update))
        flat_nodes = self.norm2(flat_nodes+self.dropout2(self.dense(flat_nodes)))
        if mask_V is not None:
            flat_nodes = flat_nodes*mask_V.reshape(-1, 1)
        flat_edges = self.edge_updater(edge_index, h=flat_nodes, edge_attr=flat_edges)
        return flat_nodes.reshape_as(h_V), flat_edges.reshape_as(h_E)

    def message(self, h_i, h_j, edge_attr, attend):
        # cat_neighbors_nodes in the source returns [edge, source], in that order.
        message = self.W3(self.act(self.W2(self.act(self.W1(torch.cat((h_i, edge_attr, h_j), -1))))))
        return message if attend is None else message*attend[:, None]

    def aggregate(self, inputs, index, neighbors, ptr=None, dim_size=None):
        # Edges are target-major and neighbor-slot-minor, constructed above.
        # PyG still gathers both endpoints and evaluates all node/edge messages.
        return inputs.reshape(dim_size, neighbors, -1).sum(1)

    def edge_update(self, h_i, h_j, edge_attr):
        message = self.W13(self.act(self.W12(self.act(self.W11(torch.cat((h_i, edge_attr, h_j), -1))))))
        return self.norm3(edge_attr+self.dropout3(message))


class PyGBackboneEncoder(nn.Module):
    """Copy official geometric features/weights and port only its three layers.

    No sequence embedding, sequence decoder or output classifier is copied.
    ``encode_packed`` is useful for exact layer-state checks; ``forward`` accepts
    full N/CA/C/O arrays, including NaNs at missing full-sequence positions.
    """

    def __init__(self, reference):
        super().__init__()
        self.features = copy.deepcopy(reference.features)
        self.W_e = copy.deepcopy(reference.W_e)
        self.encoder_layers = nn.ModuleList(PyGEncLayer(layer) for layer in reference.encoder_layers)
        self.train(reference.training)

    def encode_packed(self, coordinates, mask, position, chain, return_states=False):
        edges, index = self.features(coordinates, mask, position, chain)
        nodes = torch.zeros(edges.shape[:2]+(edges.shape[-1],), device=edges.device, dtype=edges.dtype)
        edges = self.W_e(edges)
        source_mask = mask.gather(1, index.reshape(index.shape[0], -1)).reshape_as(index)
        attend = source_mask*mask[..., None]
        states = []
        for layer in self.encoder_layers:
            nodes, edges = layer(nodes, edges, index, mask, attend)
            if return_states:
                states.append((nodes, edges))
        if return_states:
            return nodes, edges, index, states
        return nodes

    def forward(self, backbone):
        if backbone.ndim != 3 or backbone.shape[1:] != (4, 3):
            raise ValueError("Full antigen [N,4,3] N/CA/C/O array required")
        present = torch.isfinite(backbone).all(-1).all(-1)
        if not present.any():
            raise ValueError("Antigen has no complete observed backbone")
        origin = backbone[present, 1].mean(0)
        coordinates = torch.nan_to_num(backbone-origin, nan=0.)[None]
        mask = present.to(backbone.dtype)[None]
        position = torch.arange(len(backbone), device=backbone.device)[None]
        nodes = self.encode_packed(coordinates, mask, position, torch.ones_like(position))
        output = torch.cat((nodes[0], present.to(backbone.dtype)[:, None]), -1)
        if not torch.isfinite(output).all():
            raise ValueError("Nonfinite frozen structural features")
        return output
