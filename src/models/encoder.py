"""Relational atomic encoder and residue pooling.

The encoder consumes one partner graph at a time and never sees intermolecular
edges, matching the shared contract. Atom embeddings are pooled into residue
embeddings with ``atom_to_residue`` so every head works at residue level.

This is a deliberately small, swappable implementation: the interaction head
depends only on :class:`ResidueEncoder` returning ``[R_total, width]``.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import Tensor, nn

from models.features import (
    ATOM_FEATURE_DIM,
    CDR_CLASSES,
    EDGE_FEATURE_DIM,
    RESIDUE_FEATURE_DIM,
)
from pretrain.config import PretrainConfig
from pretrain.encoders.atomic import AtomicEncoder


def _mlp(sizes: list[int], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for index in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[index], sizes[index + 1]))
        if index < len(sizes) - 2:
            layers.append(nn.SiLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class RelationalLayer(nn.Module):
    """One relation-aware message-passing step over a partner's atom graph.

    Covalent and nonbonded spatial edges use separate message MLPs, so the
    model cannot silently treat a 5 Angstrom neighbor as a chemical bond.
    """

    def __init__(self, width: int, relations: int = 2, dropout: float = 0.0):
        super().__init__()
        self.relations = relations
        self.messages = nn.ModuleList(
            _mlp([2 * width + EDGE_FEATURE_DIM, width, width], dropout) for _ in range(relations)
        )
        self.update = _mlp([2 * width, width, width], dropout)
        self.norm = nn.LayerNorm(width)

    def forward(
        self, h: Tensor, edge_index: Tensor, edge_feats: Tensor, edge_type: Tensor
    ) -> Tensor:
        source, target = edge_index[0], edge_index[1]
        aggregate = torch.zeros_like(h)
        degree = torch.zeros(h.shape[0], 1, device=h.device, dtype=h.dtype)
        ones = torch.ones(edge_index.shape[1], 1, device=h.device, dtype=h.dtype)
        for relation in range(self.relations):
            selected = torch.nonzero(edge_type == relation, as_tuple=False).flatten()
            if selected.numel() == 0:
                continue
            src = source[selected]
            dst = target[selected]
            message = self.messages[relation](
                torch.cat([h[src], h[dst], edge_feats[selected]], dim=1)
            )
            aggregate = aggregate.index_add(0, dst, message)
            degree = degree.index_add(0, dst, ones[selected])
        aggregate = aggregate / degree.clamp(min=1.0)
        return h + self.update(torch.cat([self.norm(h), aggregate], dim=1))


class AtomEncoder(nn.Module):
    """Stacked relational layers over heavy atoms of a single partner."""

    def __init__(self, width: int = 128, layers: int = 4, dropout: float = 0.0):
        super().__init__()
        self.input = nn.Linear(ATOM_FEATURE_DIM, width)
        self.layers = nn.ModuleList(RelationalLayer(width, 2, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def forward(
        self, atom_feats: Tensor, edge_index: Tensor, edge_feats: Tensor, edge_type: Tensor
    ) -> Tensor:
        h = self.input(atom_feats)
        for layer in self.layers:
            h = layer(h, edge_index, edge_feats, edge_type)
        return self.norm(h)


def pool_atoms(h: Tensor, atom_to_residue: Tensor, residue_count: int) -> Tensor:
    """Mean-pool atom embeddings into their residues."""
    pooled = torch.zeros(residue_count, h.shape[1], device=h.device, dtype=h.dtype)
    counts = torch.zeros(residue_count, 1, device=h.device, dtype=h.dtype)
    pooled = pooled.index_add(0, atom_to_residue, h)
    counts = counts.index_add(
        0, atom_to_residue, torch.ones(h.shape[0], 1, device=h.device, dtype=h.dtype)
    )
    return pooled / counts.clamp(min=1.0)


class ResidueEncoder(nn.Module):
    """Atom graph plus optional sequence features to residue embeddings.

    ``plm_dim`` is the frozen ESM2 width (1280 for t33 650M). When sequence
    features are disabled the model still runs on structure alone, which is the
    ablation the reports compare against.
    """

    def __init__(
        self,
        width: int = 128,
        layers: int = 4,
        dropout: float = 0.0,
        plm_dim: int | None = 1280,
        use_cdr: bool = True,
        atomic_config: PretrainConfig | None = None,
    ):
        super().__init__()
        self.width = width
        self.use_cdr = use_cdr
        self.atomic_config = atomic_config
        self.atoms = (
            AtomicEncoder(atomic_config) if atomic_config else AtomEncoder(width, layers, dropout)
        )
        atom_width = atomic_config.feature_dim if atomic_config else width
        self.export_head = nn.Identity()
        if atomic_config and atomic_config.export_projection == "linear_norm":
            self.export_head = nn.Sequential(
                nn.Linear(atom_width, atom_width), nn.LayerNorm(atom_width)
            )
        extra = RESIDUE_FEATURE_DIM + (CDR_CLASSES + 1 if use_cdr else 0)
        self.plm = (
            nn.Sequential(nn.LayerNorm(plm_dim), nn.Linear(plm_dim, width)) if plm_dim else None
        )
        fused = atom_width + extra + (width if plm_dim else 0)
        self.fuse = _mlp([fused, width, width], dropout)
        self.norm = nn.LayerNorm(width)

    def forward(self, partner: dict[str, Tensor]) -> Tensor:
        if self.atomic_config:
            graph = SimpleNamespace(**partner, total_residues=partner["residue_feats"].shape[0])
            pooled = self.export_head(AtomicEncoder.pool_residues(self.atoms(graph), graph))
        else:
            atoms = self.atoms(
                partner["atom_feats"],
                partner["edge_index"],
                partner["edge_feats"],
                partner["edge_type"],
            )
            pooled = pool_atoms(
                atoms, partner["atom_to_residue"], partner["residue_feats"].shape[0]
            )
        blocks = [pooled, partner["residue_feats"]]
        if self.use_cdr:
            blocks.append(partner["cdr_feats"])
        if self.plm is not None:
            blocks.append(self.plm(partner["plm_feats"]))
        return self.norm(self.fuse(torch.cat(blocks, dim=1)))


class SequenceEncoder(nn.Module):
    """Project only the frozen ESM residue embeddings for the sequence control."""

    def __init__(self, width: int):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(1280), nn.Linear(1280, width))

    def forward(self, partner: dict[str, Tensor]) -> Tensor:
        return self.project(partner["plm_feats"])
