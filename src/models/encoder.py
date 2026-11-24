"""Relational atomic encoder and residue pooling.

The encoder consumes one partner graph at a time and never sees intermolecular
edges, matching the shared contract. Atom embeddings are pooled into residue
embeddings with ``atom_to_residue`` so every head works at residue level.

This is a deliberately small, swappable implementation: the interaction head
depends only on :class:`ResidueEncoder` returning ``[R_total, width]``.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch import Tensor, nn

from models.features import (
    ATOM_FEATURE_DIM,
    ATOM_SASA_INDEX,
    ATOM_SASA_PRESENT_INDEX,
    CDR_CLASSES,
    EDGE_FEATURE_DIM,
    RESIDUE_FEATURE_DIM,
)
from models.surface import SurfaceResidueEncoder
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


def pool_atoms_attention(
    h: Tensor, atom_to_residue: Tensor, residue_count: int, logits: Tensor
) -> Tensor:
    """Attention-pool atom embeddings into their residues, one softmax per residue.

    Input: ``[A, D]`` atom embeddings, their residue assignment, the residue count and
    one ``[A]`` score per atom. Output: ``[R, D]``.

    Why this exists. A residue is labelled an epitope when an antibody heavy atom comes
    within 4 A of *any* of its heavy atoms, which only solvent-exposed atoms can manage.
    Measured over 13,748 antigen residues, a residue's heavy atoms are 51.7% exposed on
    average and two residues in five have under half exposed, so an unweighted mean
    hands the head a vector in which buried atoms outvote the ones that can actually
    contact a binder. Letting the residue choose which of its atoms to listen to is the
    smallest repair that respects that.

    A residue with no atoms pools to zero, matching ``pool_atoms``'s clamped mean.
    """
    ceiling = torch.full((residue_count,), float("-inf"), device=h.device, dtype=logits.dtype)
    ceiling = ceiling.scatter_reduce(0, atom_to_residue, logits, "amax", include_self=False)
    # Residues with no atoms keep -inf; neutralise so the subtraction stays finite.
    ceiling = torch.where(torch.isfinite(ceiling), ceiling, torch.zeros_like(ceiling))
    weights = torch.exp(logits - ceiling[atom_to_residue])
    total = torch.zeros(residue_count, device=h.device, dtype=weights.dtype)
    total = total.index_add(0, atom_to_residue, weights)
    weights = weights / total[atom_to_residue].clamp(min=1.0e-12)
    pooled = torch.zeros(residue_count, h.shape[1], device=h.device, dtype=h.dtype)
    return pooled.index_add(0, atom_to_residue, weights.unsqueeze(1).to(h.dtype) * h)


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
        pooling: str = "mean",
        branches: tuple[str, ...] = ("atomic",),
        surface_config: PretrainConfig | None = None,
        chemistry_channels: int = 2,
    ):
        super().__init__()
        if pooling not in ("mean", "attention"):
            raise ValueError(f"unknown pooling {pooling!r}")
        unknown = set(branches) - {"atomic", "surface"}
        if unknown or not branches:
            raise ValueError(f"branches must be a non-empty subset of atomic/surface: {branches}")
        if "surface" in branches and surface_config is None:
            raise ValueError(
                "the surface branch needs the pretraining configuration it was run under"
            )
        self.width = width
        self.use_cdr = use_cdr
        self.atomic_config = atomic_config
        self.pooling = pooling
        self.branches = tuple(branches)
        atom_width = atomic_config.feature_dim if atomic_config else width
        self.atoms = None
        self.export_head = nn.Identity()
        if "atomic" in self.branches:
            self.atoms = (
                AtomicEncoder(atomic_config)
                if atomic_config
                else AtomEncoder(width, layers, dropout)
            )
            if atomic_config and atomic_config.export_projection == "linear_norm":
                self.export_head = nn.Sequential(
                    nn.Linear(atom_width, atom_width), nn.LayerNorm(atom_width)
                )
        self.surface = None
        if "surface" in self.branches:
            self.surface = SurfaceResidueEncoder(surface_config, chemistry_channels, width)
        extra = RESIDUE_FEATURE_DIM + (CDR_CLASSES + 1 if use_cdr else 0)
        self.plm = (
            nn.Sequential(nn.LayerNorm(plm_dim), nn.Linear(plm_dim, width)) if plm_dim else None
        )
        # The two methods under comparison differ here and nowhere else: the paper's
        # method concatenates the surface block, ours concatenates the surface block and
        # the atomic one. Everything downstream - the fusion MLP, the head, the loss -
        # is identical.
        fused = extra + (width if plm_dim else 0)
        fused += atom_width if "atomic" in self.branches else 0
        fused += width if "surface" in self.branches else 0
        self.fuse = _mlp([fused, width, width], dropout)
        self.norm = nn.LayerNorm(width)
        # Attention pooling costs one query vector and one exposure coefficient. Zero
        # initialisation makes the first step identical to the mean, so the comparison
        # against mean pooling starts from the same point rather than a random one.
        self.pool_query = None
        self.pool_exposure = None
        if pooling == "attention":
            self.pool_query = nn.Linear(atom_width, 1, bias=False)
            nn.init.zeros_(self.pool_query.weight)
            self.pool_exposure = nn.Parameter(torch.zeros(()))

    def _pool(self, atoms: Tensor, partner: dict[str, Tensor]) -> Tensor:
        """Reduce atom embeddings to one row per residue under the configured rule."""
        residues = partner["residue_feats"].shape[0]
        if self.pooling == "mean":
            return pool_atoms(atoms, partner["atom_to_residue"], residues)
        features = partner["atom_feats"]
        exposure = features[:, ATOM_SASA_INDEX] * features[:, ATOM_SASA_PRESENT_INDEX]
        logits = self.pool_query(atoms).squeeze(-1) / math.sqrt(atoms.shape[1])
        logits = logits + self.pool_exposure * exposure
        return pool_atoms_attention(atoms, partner["atom_to_residue"], residues, logits)

    def _atomic_block(self, partner: dict[str, Tensor]) -> Tensor:
        """The atomic branch's contribution: one pooled row per residue."""
        if self.atomic_config:
            graph = SimpleNamespace(**partner, total_residues=partner["residue_feats"].shape[0])
            atoms = self.atoms(graph)
            # Mean pooling keeps the pretraining stage's own reduction, so a frozen
            # encoder reproduces exactly what `pretrain.export` would have handed over.
            reduced = (
                AtomicEncoder.pool_residues(atoms, graph)
                if self.pooling == "mean"
                else self._pool(atoms, partner)
            )
            return self.export_head(reduced)
        atoms = self.atoms(
            partner["atom_feats"],
            partner["edge_index"],
            partner["edge_feats"],
            partner["edge_type"],
        )
        return self._pool(atoms, partner)

    def forward(self, partner: dict[str, Tensor]) -> Tensor:
        blocks = []
        if "atomic" in self.branches:
            blocks.append(self._atomic_block(partner))
        if "surface" in self.branches:
            blocks.append(
                self.surface(partner["surface"], partner["surface_near"], partner["surface_weight"])
            )
        blocks.append(partner["residue_feats"])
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
