"""Batched approximate-surface SurfFormer component inference, without labels.

Surface samples with equal patch counts use shared point/residue projections,
disjoint residue graphs, the author's original Encoder in batch, and masked
coupled residue attention. Point and residue counts may vary. Unequal patch
counts fall back to the unchanged single-sample forward rather than introducing
padding into an upstream attention implementation that was not written here.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch.nn import functional as F

from .asep_batch import _attend, _pad
from .asep_surface_models import SurfSurfaceModel, patch_groups


def _collate(samples, partner):
    surface_key = 'ab_surface' if partner == 'b' else 'ag_surface'
    surfaces = [sample[surface_key] for sample in samples]
    features = [sample[f'x_{partner}'] for sample in samples]
    residue_sizes = [len(value) for value in features]
    point_sizes = [len(surface['pos']) for surface in surfaces]
    if min(residue_sizes+point_sizes) <= 0:
        raise ValueError('Each surface partner must have points and residues')
    owner, edges, roffset = [], [], 0
    for sample, surface, nr, np in zip(samples, surfaces, residue_sizes, point_sizes):
        local_owner = surface['owner']
        edge = sample[f'edge_index_{partner}']
        if local_owner.dtype != torch.long or local_owner.shape != (np,):
            raise ValueError('Surface owner must contain one long residue index per point')
        if local_owner.min() < 0 or local_owner.max() >= nr:
            raise ValueError('Surface owners must remain inside their own residue graph')
        if edge.dtype != torch.long or edge.ndim != 2 or edge.shape[0] != 2:
            raise ValueError('Residue edges must be 2-by-E long tensors')
        if edge.numel() and (edge.min() < 0 or edge.max() >= nr):
            raise ValueError('Residue edges must remain inside their own sample')
        owner.append(local_owner+roffset)
        edges.append(edge+roffset)
        roffset += nr
    return dict(surfaces=surfaces, x=torch.cat(features), owner=torch.cat(owner),
                native=torch.cat([surface['x_native25'] for surface in surfaces]),
                edges=torch.cat(edges, dim=1), residue_sizes=residue_sizes,
                point_sizes=point_sizes,
                node_pos=[sample[f'node_pos_{partner}'] for sample in samples])


def _point_and_residue(model, values, partner):
    point_encoder = getattr(model, f'point_{partner}')
    residue_encoder = getattr(model, f'residue_{partner}')
    point = point_encoder(torch.cat([values['native'], values['x'][values['owner']]], dim=-1))
    residue = residue_encoder(values['x'])
    fusion = getattr(model, f'fusion_{partner}')
    if fusion is not None:
        # Offset checks above establish disjointness. These optional batch vectors
        # additionally exercise the fusion component's ownership/edge safeguards.
        point_batch = torch.repeat_interleave(torch.arange(len(values['point_sizes']), device=point.device),
                                               torch.tensor(values['point_sizes'], device=point.device))
        residue_batch = torch.repeat_interleave(torch.arange(len(values['residue_sizes']), device=point.device),
                                                 torch.tensor(values['residue_sizes'], device=point.device))
        fused = fusion(point, values['x'], values['owner'], values['edges'], point_batch, residue_batch)
        point = fused['point']
        residue = residue+fusion.point_gate.tanh()*(fused['residue']-residue)
    return point, residue


def _patches(values, point, points_per_patch):
    surfaces, point_sizes = values['surfaces'], values['point_sizes']
    if len(set(point_sizes)) == 1:
        pos = torch.stack([surface['pos'] for surface in surfaces])
        index = torch.stack([surface['patch_index'] for surface in surfaces])
        centers = pos.gather(1, index[..., None].expand(-1, -1, 3))
        group = torch.cdist(centers, pos).topk(min(points_per_patch, point_sizes[0]), largest=False).indices
        offsets = torch.arange(len(surfaces), device=point.device)*point_sizes[0]
        patch = point[group+offsets[:, None, None]].max(dim=2).values
        return patch, centers, list(group.unbind())
    patches, centers, groups, offset = [], [], [], 0
    for surface, size in zip(surfaces, point_sizes):
        group = patch_groups(surface, points_per_patch)
        patches.append(point[group+offset].max(dim=1).values)
        centers.append(surface['pos'][surface['patch_index']])
        groups.append(group)
        offset += size
    return torch.stack(patches), torch.stack(centers), groups


def _interpolate(node_positions, centers, patch):
    # Preserve each sample's original cdist algorithm and its exact neighbor
    # selection, while performing feature gathering/weighted reduction together.
    indices, weights = [], []
    for index, node_pos in enumerate(node_positions):
        distance, nearest = torch.cdist(node_pos, centers[index]).topk(min(3, centers.shape[1]), largest=False)
        weight = distance.clamp_min(1e-6).pow(-2)
        weights.append(weight/weight.sum(dim=1, keepdim=True))
        indices.append(nearest+index*centers.shape[1])
    flat = patch.reshape(-1, patch.shape[-1])
    return (flat[torch.cat(indices)]*torch.cat(weights)[..., None]).sum(dim=1)


def _coupled(refiner, b, g, context_b, context_g, values_b, values_g):
    b = refiner.seed_b(torch.cat([b, context_b], dim=-1))
    g = refiner.seed_g(torch.cat([g, context_g], dim=-1))
    for layer in range(refiner.layers):
        local_b = refiner.local_norm_b[layer](b+F.silu(refiner.local_b[layer](b, values_b['edges'])))
        local_g = refiner.local_norm_g[layer](g+F.silu(refiner.local_g[layer](g, values_g['edges'])))
        padded_b, valid_b = _pad(local_b, values_b['residue_sizes'])
        padded_g, valid_g = _pad(local_g, values_g['residue_sizes'])
        cross_b = _attend(refiner.attention_b[layer], padded_b, padded_g, valid_b, valid_g)[valid_b]
        cross_g = _attend(refiner.attention_g[layer], padded_g, padded_b, valid_g, valid_b)[valid_g]
        b = refiner.cross_norm_b[layer](local_b+cross_b)
        g = refiner.cross_norm_g[layer](local_g+cross_g)
    return b, g


def forward_surface_batch(model: SurfSurfaceModel, samples: Sequence[Mapping]):
    """Return the ordered single-forward output dictionaries for each sample.

    Only partner features, within-partner edges, surfaces, and node positions are
    read. Each partner retains its own independent coordinate frame. No labels,
    PDB identifiers, contact annotations, or cross-partner distances are read.
    """
    if not samples:
        return []
    for key in ('ab_surface', 'ag_surface'):
        counts = [len(sample[key]['patch_index']) for sample in samples]
        if len(set(counts)) != 1:
            return [model(sample) for sample in samples]
        if min(counts) == 0:
            raise ValueError('Each surface partner must have at least one patch')
    values_b, values_g = _collate(samples, 'b'), _collate(samples, 'g')
    point_b, residue_b = _point_and_residue(model, values_b, 'b')
    point_g, residue_g = _point_and_residue(model, values_g, 'g')
    patch_b, centers_b, _ = _patches(values_b, point_b, model.points_per_patch)
    patch_g, centers_g, groups_g = _patches(values_g, point_g, model.points_per_patch)
    distance_b, distance_g = torch.cdist(centers_b, centers_b), torch.cdist(centers_g, centers_g)
    for encoder in model.patch_encoder:
        next_g = encoder(patch_g, patch_b, distance_g)
        next_b = encoder(patch_b, patch_g, distance_b)
        patch_g, patch_b = next_g, next_b
    coarse = model.coarse_head(patch_g).squeeze(-1)
    context_g = _interpolate(values_g['node_pos'], centers_g, patch_g)
    context_b = _interpolate(values_b['node_pos'], centers_b, patch_b)
    if model.coupled is not None:
        residue_b, residue_g = _coupled(model.coupled, residue_b, residue_g, context_b, context_g,
                                       values_b, values_g)
    node = model.fine_head(torch.cat([residue_g, context_g], dim=-1)).squeeze(-1)
    projected_b, _ = _pad(model.contact_b(residue_b), values_b['residue_sizes'])
    projected_g, _ = _pad(model.contact_g(residue_g), values_g['residue_sizes'])
    contact = projected_b@projected_g.transpose(1, 2)/math.sqrt(model.dim)+model.contact_bias
    node_parts = node.split(values_g['residue_sizes'])
    return [dict(node=node_parts[index], coarse=coarse[index], group_index=groups_g[index],
                 contact=contact[index, :nb, :ng])
            for index, (nb, ng) in enumerate(zip(values_b['residue_sizes'], values_g['residue_sizes']))]
