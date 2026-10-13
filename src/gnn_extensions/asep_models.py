"""Small antibody-conditioned models for an AsEP component benchmark.

These are not a reproduction of pretrained SurfBind.  ``node_graph`` and
``contact_graph`` deliberately have exactly the same architecture: the runner
changes only whether the contact output receives auxiliary supervision.
``paired_capacity`` matches ``paired_graph`` in parameter count and interleaved
bidirectional attention, replacing only local GraphSAGE updates by nodewise MLPs.

Only sequence features and WITHIN-partner edges enter forward().  Contact labels,
node labels, complex coordinates and partner distances are never read here.
Contact logits use AsEP's antibody-first convention: [Nb, Ng].
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv


BACKBONE_VARIANTS = (
    "node_mlp", "node_graph", "contact_graph", "attention_graph",
    "node_capacity", "paired_graph", "paired_capacity",
)
OBJECTIVE_ALIASES = {
    "dice_graph": "node_graph", "contact_mlp": "node_mlp", "dice_mlp": "node_mlp",
    "contact_paired": "paired_graph", "dice_paired": "paired_graph",
    "shuffled_graph": "node_graph",
    "sparse_graph": "node_graph", "structured_graph": "node_graph",
    "smoothap_graph": "node_graph", "smoothap_mlp": "node_mlp", "smoothap_attention": "attention_graph",
}
VARIANTS = BACKBONE_VARIANTS + tuple(OBJECTIVE_ALIASES)


def model_inputs(sample: Mapping) -> dict[str, Tensor]:
    """Select the complete allowlist of inference inputs, excluding supervision."""
    allowed = ("x_b", "x_g", "onehot_b", "onehot_g", "edge_index_b", "edge_index_g")
    return {key: sample[key] for key in allowed if key in sample}


def shuffled_edges(edge_index: Tensor, num_nodes: int, *, seed: int = 0,
                   sample_id: str = "") -> Tensor:
    """Relabel a graph independently of features, preserving its topology.

    A stable per-ID seed avoids dependence on labels or Python's randomized hash.
    Counts, connectivity and the degree multiset remain fixed; the association of
    each residue's features with its structural neighbors is destroyed.
    """
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
    permutation = torch.randperm(num_nodes, generator=generator).to(edge_index.device)
    return permutation[edge_index]


class ResidueGraph(nn.Module):
    """Two residual GraphSAGE layers; graph edges are source->target."""

    def __init__(self, dim: int):
        super().__init__()
        self.convs = nn.ModuleList([SAGEConv(dim, dim) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])

    def step(self, x: Tensor, edge_index: Tensor, layer: int) -> Tensor:
        return self.norms[layer](x + F.silu(self.convs[layer](x, edge_index)))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for layer in range(2):
            x = self.step(x, edge_index, layer)
        return x


class DenseResidueContext(nn.Module):
    """No-edge context control, parameter-matched to the two-layer residue GNN.

    One MHA plus one LayerNorm has the same number of parameters as two
    SAGEConv+LayerNorm blocks at the same width. No positional information enters.
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        context = self.attention(x[None], x[None], x[None], need_weights=False)[0][0]
        return self.norm(x + context)


class ResidueCapacity(nn.Module):
    """Per-node capacity control with no edges and no exchange between residues."""

    def __init__(self, dim: int):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim, bias=False))
            for _ in range(2)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])

    def step(self, x: Tensor, layer: int) -> Tensor:
        return self.norms[layer](x + self.layers[layer](x))

    def forward(self, x: Tensor) -> Tensor:
        for layer in range(2):
            x = self.step(x, layer)
        return x


class AsepModel(nn.Module):
    """One graph pair per forward pass, with a common node and contact decoder.

    Args:
        variant: local encoding intervention; contact_graph equals node_graph.
        dim: small trainable working width (32 or 64 is sufficient for CPU pilots).
        features: ``plm`` uses supplied 512/480-D frozen features, ``onehot``
            uses the supplied 20-D residue identities on both partners.
        contact_node: optional explicit decoder ablation. If true, node scores are
            normalized log-sum-exp contact logits; default false keeps the node
            head identical when adding auxiliary contact supervision.
    """

    def __init__(self, variant: str = "node_graph", dim: int = 64,
                 features: str = "plm", heads: int = 4,
                 contact_node: bool = False):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {VARIANTS}")
        if features not in ("plm", "onehot"):
            raise ValueError("features must be 'plm' or 'onehot'")
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.variant, self.features = variant, features
        self.backbone_variant = OBJECTIVE_ALIASES.get(variant, variant)
        self.contact_node = contact_node
        self.dim = dim

        # Common modules are constructed first in the same order in all variants.
        # The experiment runner can also explicitly copy these shared weights.
        self.project_b = nn.Sequential(nn.Linear(512 if features == "plm" else 20, dim),
                                       nn.LayerNorm(dim), nn.SiLU())
        self.project_g = nn.Sequential(nn.Linear(480 if features == "plm" else 20, dim),
                                       nn.LayerNorm(dim), nn.SiLU())
        self.cross_attention = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.context_norm = nn.LayerNorm(dim)
        self.node_head = nn.Sequential(nn.Linear(2*dim, dim), nn.SiLU(), nn.Linear(dim, 1))
        self.contact_b = nn.Linear(dim, dim, bias=False)
        self.contact_g = nn.Linear(dim, dim, bias=False)
        self.contact_bias = nn.Parameter(torch.zeros(()))

        self.graph_b = self.graph_g = None
        self.dense_b = self.dense_g = None
        self.capacity_b = self.capacity_g = None
        if self.backbone_variant in ("node_graph", "contact_graph", "paired_graph"):
            self.graph_b, self.graph_g = ResidueGraph(dim), ResidueGraph(dim)
        elif self.backbone_variant == "attention_graph":
            self.dense_b = DenseResidueContext(dim, heads)
            self.dense_g = DenseResidueContext(dim, heads)
        elif self.backbone_variant in ("node_capacity", "paired_capacity"):
            self.capacity_b, self.capacity_g = ResidueCapacity(dim), ResidueCapacity(dim)

        if self.backbone_variant in ("paired_graph", "paired_capacity"):
            self.pair_b = nn.ModuleList([
                nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True) for _ in range(2)
            ])
            self.pair_g = nn.ModuleList([
                nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True) for _ in range(2)
            ])
            self.pair_norm_b = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
            self.pair_norm_g = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])

    def forward(self, sample: Mapping) -> dict[str, Tensor]:
        # Explicit allowlisting lets callers pass either a whole sample or already
        # stripped inputs without making supervision available to the model.
        inputs = model_inputs(sample)
        key_b, key_g = ("x_b", "x_g") if self.features == "plm" else ("onehot_b", "onehot_g")
        b, g = self.project_b(inputs[key_b]), self.project_g(inputs[key_g])
        if len(b) == 0 or len(g) == 0:
            raise ValueError("Both partners must contain at least one residue")
        if self.variant == "shuffled_graph":
            # ID is used only to reproducibly randomize the negative control; it
            # never enters a trainable feature or the actual graph model.
            identifier = str(sample.get("id", ""))
            inputs["edge_index_b"] = shuffled_edges(inputs["edge_index_b"], len(b),
                                                     sample_id=f"{identifier}:b")
            inputs["edge_index_g"] = shuffled_edges(inputs["edge_index_g"], len(g),
                                                     sample_id=f"{identifier}:g")

        if self.backbone_variant in ("paired_graph", "paired_capacity"):
            for layer in range(2):
                if self.backbone_variant == "paired_graph":
                    b_local = self.graph_b.step(b, inputs["edge_index_b"], layer)
                    g_local = self.graph_g.step(g, inputs["edge_index_g"], layer)
                else:
                    # Same two local update positions and bidirectional attention
                    # as paired_graph, replacing only graph aggregation by MLPs.
                    b_local = self.capacity_b.step(b, layer)
                    g_local = self.capacity_g.step(g, layer)
                # Compute both directions from the same pre-update representations.
                b_context = self.pair_b[layer](b_local[None], g_local[None], g_local[None],
                                                need_weights=False)[0][0]
                g_context = self.pair_g[layer](g_local[None], b_local[None], b_local[None],
                                                need_weights=False)[0][0]
                b = self.pair_norm_b[layer](b_local + b_context)
                g = self.pair_norm_g[layer](g_local + g_context)
        elif self.graph_b is not None:
            b = self.graph_b(b, inputs["edge_index_b"])
            g = self.graph_g(g, inputs["edge_index_g"])
        elif self.dense_b is not None:
            b, g = self.dense_b(b), self.dense_g(g)
        elif self.capacity_b is not None:
            b, g = self.capacity_b(b), self.capacity_g(g)

        # Common antigen queries attend to antibody keys/values; no complex frame.
        context = self.cross_attention(g[None], b[None], b[None], need_weights=False)[0][0]
        conditioned_g = self.context_norm(g + context)
        node = self.node_head(torch.cat([g, conditioned_g], dim=-1)).squeeze(-1)
        contact = self.contact_b(b) @ self.contact_g(conditioned_g).T / math.sqrt(self.dim)
        contact = contact + self.contact_bias
        if self.contact_node:
            node = torch.logsumexp(contact, dim=0) - math.log(len(b))
        return {"node": node, "contact": contact}

