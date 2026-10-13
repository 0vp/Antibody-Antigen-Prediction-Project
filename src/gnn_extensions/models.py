"""Geometric graph components operating on SurfFormer's encoded surface tensors.

The full upstream dMaSIF/PyMol/CUDA pipeline is not required for component tests.
All learned geometric inputs are scalar invariants, including normal-dot-products.
Antibody and antigen are processed separately until feature-only cross attention.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import torch
from torch import nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


def load_upstream_encoder(source: Path):
    """Load ONLY three audited, dependency-free upstream attention classes by AST.

    No top-level upstream statements or CUDA imports execute. Source remains in
    the separately cloned original repository; we do not vendor its implementation.
    """
    names = {'PositionWiseFeedForward', 'MultiHeadAttention', 'Encoder'}
    tree = ast.parse(source.read_text(encoding='utf8'))
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError('upstream attention classes not found')
    namespace = dict(torch=torch, nn=nn, math=math)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['Encoder']


def local_edges(pos, k=6):
    """Directed kNN edges with source->target convention; no self loops.

    torch.cdist avoids optional torch-cluster wheels for CPU smoke runs. Production
    use should use a spatial neighbor index for large clouds.
    """
    if len(pos) < 2:
        return torch.empty(2, 0, dtype=torch.long, device=pos.device)
    d = torch.cdist(pos, pos)
    d.fill_diagonal_(float('inf'))
    source = d.topk(min(k, len(pos)-1), largest=False).indices
    target = torch.arange(len(pos), device=pos.device)[:, None].expand_as(source)
    return torch.stack([source.reshape(-1), target.reshape(-1)])


def edge_invariants(pos, normal, edge_index):
    source, target = edge_index
    delta = pos[source] - pos[target]
    distance = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    direction = delta / distance
    return torch.cat([distance / 10,
                      (normal[source] * normal[target]).sum(-1, keepdim=True),
                      (normal[target] * direction).sum(-1, keepdim=True),
                      (normal[source] * direction).sum(-1, keepdim=True)], dim=-1)


class GeometricMessagePassing(MessagePassing):
    """Edge-conditioned residual update inspired by EdgeConv/GraphGPS.

    Unlike DGCNN, neighbors are fixed in geometric space, not dynamically learned.
    The identity residual is important: indiscriminate averaging can blur epitopes.
    """
    def __init__(self, dim, gated=False):
        super().__init__(aggr='mean')
        self.message_mlp = nn.Sequential(nn.Linear(2*dim+4, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.update_mlp = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Parameter(torch.zeros(())) if gated else None

    def forward(self, x, pos, normal, edge_index=None):
        edge_index = local_edges(pos) if edge_index is None else edge_index
        edge_attr = edge_invariants(pos, normal, edge_index)
        aggregate = self.propagate(edge_index, x=x, edge_attr=edge_attr, size=(len(x),len(x)))
        updated = self.norm(x + self.update_mlp(torch.cat([x, aggregate], dim=-1)))
        return updated if self.gate is None else x + self.gate.tanh() * (updated-x)

    def message(self, x_i, x_j, edge_attr):
        return self.message_mlp(torch.cat([x_i, x_j-x_i, edge_attr], dim=-1))


class PatchGraphEncoder(nn.Module):
    """Idea 1: local graph updates before existing global and binder attention."""
    def __init__(self, dim, layers=1, gated=False):
        super().__init__()
        self.layers = nn.ModuleList([GeometricMessagePassing(dim,gated=gated) for _ in range(layers)])

    def forward(self, features, centers, normals):
        edges = local_edges(centers)
        for layer in self.layers:
            features = layer(features, centers, normals, edges)
        return features


class AttentivePropagation(MessagePassing):
    """Idea 2: learned bipartite patch->point propagation with geometric edges.

    Inspired by Point Transformer's feature-conditioned local attention; scalar
    invariant edge descriptors replace raw XYZ offsets to retain rotation invariance.
    This is an adaptation, not a reimplementation of that paper's vector attention.
    """
    def __init__(self, dim):
        super().__init__(aggr='add')
        self.score = nn.Sequential(nn.Linear(2*dim+2, dim), nn.SiLU(), nn.Linear(dim,1))
        self.value = nn.Linear(dim,dim)

    def forward(self, patch_x, point_x, patch_pos, point_pos, patch_n, point_n, k=3):
        distance, source = torch.cdist(point_pos, patch_pos).topk(min(k,len(patch_pos)),largest=False)
        target = torch.arange(len(point_pos),device=point_pos.device)[:,None].expand_as(source)
        edge = torch.stack([source.reshape(-1),target.reshape(-1)])
        dot = (patch_n[edge[0]] * point_n[edge[1]]).sum(-1,keepdim=True)
        attr = torch.cat([distance.reshape(-1,1)/10,dot],dim=-1)
        return self.propagate(edge,x=(patch_x,point_x),edge_attr=attr,size=(len(patch_x),len(point_x)))

    def message(self,x_j,x_i,edge_attr,index,ptr,size_i):
        score = self.score(torch.cat([x_i,x_j,edge_attr],dim=-1))
        weight = softmax(score,index,ptr,size_i)
        return weight * self.value(x_j)


class GraphSurfaceDecoder(nn.Module):
    """Fuse binder-conditioned patch messages with local features, then refine."""
    def __init__(self,dim,refine=True,learned=True):
        super().__init__()
        self.learned = learned
        self.propagation = AttentivePropagation(dim) if learned else None
        self.fuse = nn.Sequential(nn.Linear(2*dim,dim),nn.SiLU(),nn.Linear(dim,dim))
        self.refine = GeometricMessagePassing(dim) if refine else None
        self.classifier = nn.Linear(dim,1)

    def forward(self,patch_x,point_x,patch_pos,point_pos,patch_n,point_n):
        if self.learned:
            propagated = self.propagation(patch_x,point_x,patch_pos,point_pos,patch_n,point_n)
        else:
            distance,index = torch.cdist(point_pos,patch_pos).topk(min(3,len(patch_pos)),largest=False)
            weights = distance.clamp_min(1e-6).pow(-2)
            weights = weights/weights.sum(-1,keepdim=True)
            propagated = (patch_x[index]*weights[...,None]).sum(1)
        features = self.fuse(torch.cat([point_x,propagated],dim=-1))
        if self.refine is not None:
            features = self.refine(features,point_pos,point_n)
        return self.classifier(features).squeeze(-1)


class PilotModel(nn.Module):
    """Matched component harness; common small point MLP replaces dMaSIF.

    baseline: exact upstream attention, coarse center labels, nearest-patch output.
    graph_patch: adds patch graph; graph_decoder: adds dense decoder/loss.
    dense_mlp: paper-style inverse-distance interpolation + skip-feature control.
    capacity: extra per-patch MLP, controlling for more parameters without edges.
    """
    def __init__(self,encoder_class,variant='baseline',dim=32,residual=False):
        super().__init__()
        self.variant=variant
        self.residual=residual
        self.point_encoder=nn.Sequential(nn.Linear(25,dim),nn.SiLU(),nn.Linear(dim,dim))
        self.patch_graph=PatchGraphEncoder(dim,gated=residual) if variant in ('graph_patch','combined') else None
        self.capacity=nn.Sequential(nn.Linear(dim,dim*4),nn.SiLU(),nn.Linear(dim*4,dim),nn.LayerNorm(dim)) if variant=='capacity' else None
        self.attention=encoder_class(dim,dim,4,0.,partner='surface')
        self.classifier=nn.Sequential(nn.Linear(dim,dim//2),nn.ReLU(),nn.Linear(dim//2,1))
        self.decoder=GraphSurfaceDecoder(dim,refine=True,learned=True) if variant in ('graph_decoder','combined') else (
            GraphSurfaceDecoder(dim,refine=False,learned=False) if variant=='dense_mlp' else None)
        self.decoder_gate=nn.Parameter(torch.zeros(())) if residual and self.decoder is not None else None

    def encode(self,surface):
        point_x=self.point_encoder(surface['x'])
        index=surface['patch_index']
        centers=surface['pos'][index]
        groups=torch.cdist(centers,surface['pos']).topk(min(12,len(point_x)),largest=False).indices
        patch_x=point_x[groups].max(1).values
        normals=surface['normal'][index]
        if self.patch_graph is not None:
            patch_x=self.patch_graph(patch_x,centers,normals)
        if self.capacity is not None:
            patch_x=patch_x+self.capacity(patch_x)
        return point_x,patch_x,centers,normals

    def forward(self,sample):
        ag,ab=sample['ag'],sample['ab']
        point_x,patch_x,centers,normals=self.encode(ag)
        _,antibody_x,_,_=self.encode(ab)
        patch_x=self.attention(patch_x[None],antibody_x[None],torch.cdist(centers,centers)[None])[0]
        coarse=self.classifier(patch_x).squeeze(-1)
        if self.decoder is None:
            nearest=torch.cdist(ag['pos'],centers).argmin(-1)
            fine=coarse[nearest]
        else:
            fine=self.decoder(patch_x,point_x,centers,ag['pos'],normals,ag['normal'])
            if self.decoder_gate is not None:
                nearest=torch.cdist(ag['pos'],centers).argmin(-1)
                fine=coarse[nearest]+self.decoder_gate.tanh()*fine
        return dict(coarse=coarse,fine=fine)
