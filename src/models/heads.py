"""Partner-conditioned multi-head interaction head.

The head answers an antibody-specific question: given this antibody, which
antigen residues does it contact? Antigen residues are queries; antibody
residues are keys and values, so the antigen representation is conditioned on
the particular binder rather than scoring generic antigenicity.

Two outputs share one trunk:

* epitope logits, one per antigen residue, shape ``[B, Rg]``
* contact logits, one per residue pair, shape ``[B, Ra, Rg]``

Both are produced from multi-head projections. Padding is masked everywhere, so
batched examples of different sizes never attend to or score padded slots.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class CrossAttentionBlock(nn.Module):
    """Pre-norm antigen self-attention, antibody cross-attention and feed-forward."""

    def __init__(self, width: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_norm_query = nn.LayerNorm(width)
        self.cross_norm_key = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, antigen: Tensor, antibody: Tensor, antigen_pad: Tensor, antibody_pad: Tensor
    ) -> Tensor:
        normed = self.self_norm(antigen)
        attended, _ = self.self_attention(
            normed, normed, normed, key_padding_mask=antigen_pad, need_weights=False
        )
        antigen = antigen + self.dropout(attended)

        query = self.cross_norm_query(antigen)
        key = self.cross_norm_key(antibody)
        attended, _ = self.cross_attention(
            query, key, key, key_padding_mask=antibody_pad, need_weights=False
        )
        antigen = antigen + self.dropout(attended)

        return antigen + self.dropout(self.ffn(self.ffn_norm(antigen)))


class MultiHeadContactScorer(nn.Module):
    """Low-rank multi-head bilinear scorer over antibody-antigen residue pairs.

    Each head owns a projection pair, so different heads can specialize on
    different interaction geometries. Head scores are combined by a learned
    weighting rather than a plain sum.
    """

    def __init__(self, width: int, heads: int, head_dim: int = 32):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.query = nn.Linear(width, heads * head_dim)
        self.key = nn.Linear(width, heads * head_dim)
        self.combine = nn.Linear(heads, 1)
        self.antigen_bias = nn.Linear(width, 1)
        self.antibody_bias = nn.Linear(width, 1)

    def forward(self, antigen: Tensor, antibody: Tensor) -> Tensor:
        batch, n_ag, _ = antigen.shape
        n_ab = antibody.shape[1]
        query = self.query(antigen).view(batch, n_ag, self.heads, self.head_dim)
        key = self.key(antibody).view(batch, n_ab, self.heads, self.head_dim)
        # [B, heads, Ra, Rg] from per-head dot products, scaled like attention logits.
        scores = torch.einsum("bqhd,bkhd->bhkq", query, key) / math.sqrt(self.head_dim)
        pooled = self.combine(scores.permute(0, 2, 3, 1)).squeeze(-1)  # [B, Ra, Rg]
        return pooled + self.antibody_bias(antibody) + self.antigen_bias(antigen).transpose(1, 2)


class InteractionHead(nn.Module):
    """Stacked cross-attention blocks with epitope and contact outputs."""

    def __init__(
        self,
        width: int = 128,
        heads: int = 8,
        layers: int = 3,
        dropout: float = 0.1,
        contact_head_dim: int = 32,
    ):
        super().__init__()
        self.antibody_norm = nn.LayerNorm(width)
        self.antibody_self = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.blocks = nn.ModuleList(
            CrossAttentionBlock(width, heads, dropout) for _ in range(layers)
        )
        self.output_norm = nn.LayerNorm(width)
        self.epitope = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, 1)
        )
        self.contacts = MultiHeadContactScorer(width, heads, contact_head_dim)

    def forward(
        self,
        antigen: Tensor,
        antibody: Tensor,
        antigen_mask: Tensor,
        antibody_mask: Tensor,
    ) -> dict[str, Tensor]:
        """``*_mask`` is True for real residues and False for padding."""
        antigen_pad = ~antigen_mask
        antibody_pad = ~antibody_mask

        normed = self.antibody_norm(antibody)
        attended, _ = self.antibody_self(
            normed, normed, normed, key_padding_mask=antibody_pad, need_weights=False
        )
        antibody = antibody + attended

        for block in self.blocks:
            antigen = block(antigen, antibody, antigen_pad, antibody_pad)

        antigen = self.output_norm(antigen)
        return {
            "epitope_logits": self.epitope(antigen).squeeze(-1),
            "contact_logits": self.contacts(antigen, antibody),
        }


class EpitopeModel(nn.Module):
    """Shared-weight residue encoder plus the partner-conditioned head.

    Both partners go through the same encoder: an antibody chain and an antigen
    chain are both protein, and sharing weights lets pretraining on unlabeled
    chains transfer to both sides.
    """

    def __init__(self, encoder: nn.Module, head: InteractionHead):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def encode_padded(self, partner: dict[str, Tensor], batch_size: int) -> tuple[Tensor, Tensor]:
        residues = self.encoder(partner)
        slots = partner["residue_slot"]
        batch_index = partner["residue_batch"]
        width = residues.shape[1]
        max_slots = int(partner["residue_counts"].max().item())
        padded = residues.new_zeros(batch_size, max_slots, width)
        mask = torch.zeros(batch_size, max_slots, dtype=torch.bool, device=residues.device)
        padded[batch_index, slots] = residues
        mask[batch_index, slots] = True
        return padded, mask

    def forward(self, batch: dict) -> dict[str, Tensor]:
        size = int(batch["size"])
        antibody, antibody_mask = self.encode_padded(batch["antibody"], size)
        antigen, antigen_mask = self.encode_padded(batch["antigen"], size)
        outputs = self.head(antigen, antibody, antigen_mask, antibody_mask)
        outputs["antigen_mask"] = antigen_mask
        outputs["antibody_mask"] = antibody_mask
        return outputs
