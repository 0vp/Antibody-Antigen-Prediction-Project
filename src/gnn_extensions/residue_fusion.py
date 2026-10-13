"""Label-free residue/surface fusion for an already encoded protein partner.

SurfBind already aggregates nearby residue chemistry into its surface encoder.
This component adds pretrained residue context and explicit residue connectivity
*beyond* that local chemistry. It is an optional hook between point encoding and
patch pooling; it is not an executed end-to-end SurfBind integration or evidence
of an accuracy improvement.

Call the same component separately for antigen and antibody. For batches, use a
disjoint residue graph and global ``point_owner`` indices. No complex pose, label,
antibody-antigen edge, or coordinate tensor is accepted by the component.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv


class NodewiseMatchedUpdate(nn.Module):
    """Edge-free control with exactly the trainable size of SAGEConv(dim, dim).

    SAGE has a neighbor linear map with bias and a root linear map without bias:
    2*dim^2+dim parameters. This control uses a linear map on two local feature
    views, [x, SiLU(x)], with the same count and no neighbor information.
    """
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(2*dim, dim)

    def forward(self, x, edge_index=None):
        return self.linear(torch.cat([x, F.silu(x)], dim=-1))


class ResidueSurfaceFusion(nn.Module):
    """Surface->residue mean pooling, residual updates, residue->surface fusion.

    ``residue_features`` can concatenate native scalars and frozen ESM features.
    Freezing the language model is the caller's responsibility; cached embeddings
    need no ESM dependency at inference. Both modes receive identical features,
    incidence mappings, fusion layers, and numbers of trainable parameters.

    Args:
        point_dim: Width of the upstream encoded surface point features.
        residue_dim: Width of concatenated native/pretrained residue features.
        hidden_dim: Width of the residue graph; defaults to point_dim.
        layers: Number of residual residue updates.
        mode: ``graph`` for GraphSAGE, ``mlp`` for the matched control.
        aggregation: ``mean`` or ``max`` neighborhood reduction for GraphSAGE.
        identity_init: Start the surface residual gate at zero, preserving the
            upstream point features exactly when adding a new pretrained hook.
            Residue outputs remain available for optional auxiliary supervision.
    """
    def __init__(self, point_dim, residue_dim, hidden_dim=None, layers=2,
                 mode='graph', identity_init=True, aggregation='mean'):
        super().__init__()
        if mode not in ('graph', 'mlp'):
            raise ValueError("mode must be 'graph' or 'mlp'")
        if aggregation not in ('mean', 'max'):
            raise ValueError("aggregation must be 'mean' or 'max'")
        if layers < 0:
            raise ValueError('layers must be nonnegative')
        hidden_dim = point_dim if hidden_dim is None else hidden_dim
        if min(point_dim, residue_dim, hidden_dim) <= 0:
            raise ValueError('feature dimensions must be positive')
        self.point_dim = point_dim
        self.residue_dim = residue_dim
        self.hidden_dim = hidden_dim
        self.mode = mode
        self.point_projection = nn.Linear(point_dim, hidden_dim)
        self.residue_projection = nn.Linear(residue_dim, hidden_dim)
        self.incidence_update = nn.Sequential(nn.Linear(2*hidden_dim+1, hidden_dim),
                                              nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.incidence_norm = nn.LayerNorm(hidden_dim)
        self.updates = nn.ModuleList([
            SAGEConv(hidden_dim, hidden_dim, aggr=aggregation) if mode == 'graph'
            else NodewiseMatchedUpdate(hidden_dim)
            for _ in range(layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
        self.point_update = nn.Sequential(nn.Linear(point_dim+hidden_dim, point_dim),
                                           nn.SiLU(), nn.Linear(point_dim, point_dim))
        self.point_gate = nn.Parameter(torch.tensor(0. if identity_init else .5))

    @staticmethod
    def _check_inputs(point_features, residue_features, point_owner, edge_index,
                      point_batch, residue_batch):
        if point_features.ndim != 2 or residue_features.ndim != 2:
            raise ValueError('point_features and residue_features must be matrices')
        if point_features.device != residue_features.device:
            raise ValueError('point and residue features must share a device')
        if point_features.dtype != residue_features.dtype:
            raise ValueError('point and residue features must share a dtype')
        if point_owner.dtype != torch.long or point_owner.shape != (len(point_features),):
            raise ValueError('point_owner must be a long vector with one index per point')
        if edge_index.dtype != torch.long or edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError('edge_index must be a 2-by-E long tensor')
        if point_owner.device != point_features.device or edge_index.device != point_features.device:
            raise ValueError('features and indices must share a device')
        n_residue = len(residue_features)
        if len(point_owner) and (point_owner.min() < 0 or point_owner.max() >= n_residue):
            raise ValueError('point_owner contains an out-of-range residue index')
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= n_residue):
            raise ValueError('edge_index contains an out-of-range residue index')
        if (point_batch is None) != (residue_batch is None):
            raise ValueError('point_batch and residue_batch must be supplied together')
        if point_batch is not None:
            if point_batch.shape != (len(point_features),) or residue_batch.shape != (n_residue,):
                raise ValueError('batch vectors must contain one index per point/residue')
            if point_batch.device != point_features.device or residue_batch.device != point_features.device:
                raise ValueError('batch vectors and features must share a device')
            if not torch.equal(point_batch, residue_batch[point_owner]):
                raise ValueError('surface-residue ownership crosses batch boundaries')
            source, target = edge_index
            if not torch.equal(residue_batch[source], residue_batch[target]):
                raise ValueError('residue graph contains an edge across batch boundaries')

    def forward(self, point_features, residue_features, point_owner, edge_index,
                point_batch=None, residue_batch=None):
        """Return ``{'point': [P,Dp], 'residue': [R,H], 'surface_count': [R]}``.

        Residues with no sampled surface points receive a zero pooled feature and
        an explicit absence flag; they still provide native/ESM graph context.
        Within-partner residue edges use source->target PyG convention.
        """
        self._check_inputs(point_features, residue_features, point_owner, edge_index,
                           point_batch, residue_batch)
        if point_features.shape[1] != self.point_dim or residue_features.shape[1] != self.residue_dim:
            raise ValueError('input feature widths do not match the configured dimensions')
        point_hidden = self.point_projection(point_features)
        residue_hidden = self.residue_projection(residue_features)
        pooled = point_hidden.new_zeros(len(residue_features), self.hidden_dim)
        pooled.index_add_(0, point_owner, point_hidden)
        count = torch.bincount(point_owner, minlength=len(residue_features))
        pooled = pooled/count.clamp_min(1).to(pooled.dtype)[:, None]
        present = (count > 0).to(pooled.dtype)[:, None]
        residue_hidden = self.incidence_norm(residue_hidden+self.incidence_update(
            torch.cat([residue_hidden, pooled, present], dim=-1)))
        for update, norm in zip(self.updates, self.norms):
            residue_hidden = norm(residue_hidden+F.silu(update(residue_hidden, edge_index)))
        point_message = self.point_update(torch.cat([point_features, residue_hidden[point_owner]], dim=-1))
        point_output = point_features+self.point_gate.tanh()*point_message
        return dict(point=point_output, residue=residue_hidden, surface_count=count)
