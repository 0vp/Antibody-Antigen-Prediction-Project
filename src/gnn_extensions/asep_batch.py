"""Disjoint-graph and masked-attention batching for the AsEP component models.

``forward_batch(model, samples)`` returns the same ordered list of node/contact
outputs as calling ``model(sample)`` repeatedly. It adds no parameters and never
reads supervision or coordinates. Graphs remain disjoint; padding is excluded
from every attention key/value set and all returned query positions.

This module leaves AsepModel.forward unchanged, so existing experiment code and
provenance remain explicit. Batched training must still document its optimizer
batch size and loss reduction; equivalent forward passes do not imply identical
training to taking an optimizer step after each individual complex.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .asep_models import AsepModel, model_inputs, shuffled_edges


def _pad(flat: Tensor, sizes: list[int]) -> tuple[Tensor, Tensor]:
    padded = pad_sequence(flat.split(sizes), batch_first=True)
    valid = torch.arange(padded.shape[1], device=flat.device)[None] < torch.tensor(sizes, device=flat.device)[:, None]
    return padded, valid


def _attend(attention, query: Tensor, key: Tensor, query_valid: Tensor,
            key_valid: Tensor) -> Tensor:
    output = attention(query, key, key, key_padding_mask=~key_valid,
                       need_weights=False)[0]
    return output.masked_fill(~query_valid[..., None], 0.)


def _edges(inputs: list[dict[str, Tensor]], partner: str, sizes: list[int],
           samples: Sequence[Mapping], shuffled: bool, device) -> Tensor:
    pieces, offset = [], 0
    for sample, values, size in zip(samples, inputs, sizes):
        edge = values[f'edge_index_{partner}']
        if edge.dtype != torch.long or edge.ndim != 2 or edge.shape[0] != 2:
            raise ValueError('Within-partner edges must be 2-by-E long tensors')
        if edge.device != device:
            raise ValueError('Within-partner edges and features must share a device')
        if edge.numel() and (edge.min() < 0 or edge.max() >= size):
            raise ValueError('Within-partner edges must index only their own sample')
        if shuffled:
            edge = shuffled_edges(edge, size, sample_id=f"{sample.get('id', '')}:{partner}")
        pieces.append(edge+offset)
        offset += size
    return torch.cat(pieces, dim=1)


def forward_batch(model: AsepModel, samples: Sequence[Mapping]) -> list[dict[str, Tensor]]:
    """Batch variable-size graph pairs with gradients and inference allowlisting.

    Empty lists return an empty list; individual empty partners are rejected just
    as in AsepModel.forward. The sole metadata read is each sample ID when the
    deterministic shuffled-graph negative control is requested.
    """
    if not samples:
        return []
    inputs = [model_inputs(sample) for sample in samples]
    key_b, key_g = ('x_b', 'x_g') if model.features == 'plm' else ('onehot_b', 'onehot_g')
    sizes_b = [len(values[key_b]) for values in inputs]
    sizes_g = [len(values[key_g]) for values in inputs]
    if min(sizes_b+sizes_g) == 0:
        raise ValueError('Both partners must contain at least one residue')
    b = model.project_b(torch.cat([values[key_b] for values in inputs]))
    g = model.project_g(torch.cat([values[key_g] for values in inputs]))
    edges_b = edges_g = None
    if model.graph_b is not None:
        shuffle = model.variant == 'shuffled_graph'
        edges_b = _edges(inputs, 'b', sizes_b, samples, shuffle, b.device)
        edges_g = _edges(inputs, 'g', sizes_g, samples, shuffle, g.device)

    if model.backbone_variant in ('paired_graph', 'paired_capacity'):
        for layer in range(2):
            if model.backbone_variant == 'paired_graph':
                b_local = model.graph_b.step(b, edges_b, layer)
                g_local = model.graph_g.step(g, edges_g, layer)
            else:
                b_local = model.capacity_b.step(b, layer)
                g_local = model.capacity_g.step(g, layer)
            padded_b, valid_b = _pad(b_local, sizes_b)
            padded_g, valid_g = _pad(g_local, sizes_g)
            # Both directions use the same pre-update partner representations.
            b_context = _attend(model.pair_b[layer], padded_b, padded_g, valid_b, valid_g)[valid_b]
            g_context = _attend(model.pair_g[layer], padded_g, padded_b, valid_g, valid_b)[valid_g]
            b = model.pair_norm_b[layer](b_local+b_context)
            g = model.pair_norm_g[layer](g_local+g_context)
    elif model.graph_b is not None:
        b, g = model.graph_b(b, edges_b), model.graph_g(g, edges_g)
    elif model.dense_b is not None:
        padded_b, valid_b = _pad(b, sizes_b)
        padded_g, valid_g = _pad(g, sizes_g)
        b = model.dense_b.norm(b+_attend(model.dense_b.attention, padded_b, padded_b, valid_b, valid_b)[valid_b])
        g = model.dense_g.norm(g+_attend(model.dense_g.attention, padded_g, padded_g, valid_g, valid_g)[valid_g])
    elif model.capacity_b is not None:
        b, g = model.capacity_b(b), model.capacity_g(g)

    padded_b, valid_b = _pad(b, sizes_b)
    padded_g, valid_g = _pad(g, sizes_g)
    context = _attend(model.cross_attention, padded_g, padded_b, valid_g, valid_b)[valid_g]
    conditioned_g = model.context_norm(g+context)
    node = model.node_head(torch.cat([g, conditioned_g], dim=-1)).squeeze(-1)
    projected_b, _ = _pad(model.contact_b(b), sizes_b)
    projected_g, _ = _pad(model.contact_g(conditioned_g), sizes_g)
    contact = projected_b@projected_g.transpose(1, 2)/math.sqrt(model.dim)+model.contact_bias
    nodes = node.split(sizes_g)
    outputs = []
    for index, (nb, ng) in enumerate(zip(sizes_b, sizes_g)):
        sample_contact = contact[index, :nb, :ng]
        sample_node = nodes[index]
        if model.contact_node:
            sample_node = torch.logsumexp(sample_contact, dim=0)-math.log(nb)
        outputs.append(dict(node=sample_node, contact=sample_contact))
    return outputs
