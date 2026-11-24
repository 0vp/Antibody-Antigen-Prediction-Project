"""WALLE, the antibody-specific epitope baseline from the AsEP benchmark.

Liu, Denzler, Chen, Martin and Paige, "AsEP: Benchmarking Deep Learning Methods for
Antibody-specific Epitope Prediction", NeurIPS 2024 Datasets and Benchmarks Track,
arXiv:2407.18184. Reference implementation ``PyGAbAgIntGAE`` in
``asep/model/asepv1_model.py`` of ``github.com/biochunan/AsEP-dataset`` (MIT).

The model is a two-tower graph autoencoder. The antibody and antigen graphs are encoded
by two independent GCN stacks with no shared weights, **no cross-attention and no
message passing between them**; the towers meet only in an inner-product decoder that
scores every (CDR residue, antigen residue) pair. The epitope prediction for an antigen
residue is read out of that pair matrix.

Deviations from the reference, all forced by this project's release and all of which
*disadvantage* WALLE, so a win over it here is not a win over WALLE as published:

* **Antibody features.** WALLE uses AntiBERTy (512-d) for the antibody and ESM2 for the
  antigen. This release ships only ESM2-650M (1280-d), so both towers get ESM2. AsEP's
  own ablation puts ESM2-on-both at MCC 0.196 against 0.264 for AntiBERTy + ESM2, so
  this costs WALLE roughly a quarter of its MCC before training starts. Our antigen
  side does match AsEP's best configuration, which used ESM2-650M.
* **Contact definition.** WALLE calls a pair in contact below 4.5 A; this benchmark's
  labels use 4 A. We train and score WALLE on this benchmark's 4 A labels so that every
  arm answers the same question, rather than reproducing AsEP's task.
* **Surface filter.** WALLE keeps antigen residues with DSSP RSA > 0; we use this
  release's ``surface_mask``, which is ``residue_sasa > 0`` from Shrake-Rupley. Close
  but not identical.

Faithful to the reference: two GCN layers per tower with the first doing the projection,
ReLU after the first only, no dropout or normalisation in the encoder, inner-product
decoder, intra-graph edges collapsed to residues from heavy-atom distances, the
positively weighted edge-level objective and its edge-count regulariser.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def normalized_adjacency(edge_index: Tensor, nodes: int) -> tuple[Tensor, Tensor]:
    """Symmetric normalisation with self-loops, matching ``GCNConv(normalize=True)``.

    Input: ``[2, E]`` edges and the node count. Output: the edge list with self-loops
    appended and its ``D^-1/2 (A + I) D^-1/2`` weights.

    The edge list must already contain both directions of every edge, as the reference's
    does: it stores ``dense_to_sparse`` of a symmetric matrix. Nothing here symmetrises,
    so a one-directional edge would give an asymmetric operator and a silently different
    model.

    Self-loops are *added* rather than assumed. The reference's stored adjacency already
    carries a diagonal, because it collapses atom pairs to residues and two heavy atoms
    of one residue are always within the cutoff; PyG collapses that to a single weight-1
    self-loop, which is what this reproduces. Building ``A + I`` by hand on top of an
    adjacency that already has a diagonal would double-count it.
    """
    if edge_index.numel() and int(edge_index.max()) >= nodes:
        raise ValueError("edge_index addresses a node outside the graph")
    device = edge_index.device
    loops = torch.arange(nodes, device=device)
    kept = edge_index[:, edge_index[0] != edge_index[1]] if edge_index.numel() else edge_index
    full = torch.cat([kept, torch.stack([loops, loops])], dim=1)
    degree = torch.zeros(nodes, device=device, dtype=torch.float32)
    degree.index_add_(0, full[1], torch.ones(full.shape[1], device=device))
    inverse_sqrt = degree.clamp(min=1.0).pow(-0.5)
    return full, inverse_sqrt[full[0]] * inverse_sqrt[full[1]]


class GraphConvolution(nn.Module):
    """One GCN layer: transform, then propagate over the normalised adjacency."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)

    def forward(self, features: Tensor, edge_index: Tensor, weight: Tensor) -> Tensor:
        transformed = self.linear(features)
        out = torch.zeros_like(transformed)
        messages = transformed[edge_index[0]] * weight.unsqueeze(1)
        return out.index_add(0, edge_index[1], messages)


class WalleTower(nn.Module):
    """One side's encoder: ``GCNConv(in -> 128) -> ReLU -> GCNConv(128 -> 64)``.

    The projection to 128 *is* the first convolution, as in the reference; reading the
    paper's "project to 128 then two GNN layers" as three layers would be wrong.
    """

    def __init__(self, in_features: int, hidden: int = 128, out_features: int = 64):
        super().__init__()
        self.first = GraphConvolution(in_features, hidden)
        self.second = GraphConvolution(hidden, out_features)

    def forward(self, features: Tensor, edge_index: Tensor) -> Tensor:
        edges, weight = normalized_adjacency(edge_index, features.shape[0])
        hidden = torch.relu(self.first(features, edges, weight))
        # No activation on the output layer, matching act_list [null].
        return self.second(hidden, edges, weight)


class Walle(nn.Module):
    """Two independent towers and an inner-product bipartite decoder."""

    def __init__(
        self,
        antibody_features: int,
        antigen_features: int,
        hidden: int = 128,
        embedding: int = 64,
        decoder: str = "inner_prod",
    ):
        super().__init__()
        if decoder not in ("inner_prod", "bilinear"):
            raise ValueError(f"unknown decoder {decoder!r}")
        self.antibody = WalleTower(antibody_features, hidden, embedding)
        self.antigen = WalleTower(antigen_features, hidden, embedding)
        self.decoder = decoder
        self.bilinear = None
        if decoder == "bilinear":
            self.bilinear = nn.Parameter(torch.empty(embedding, embedding))
            nn.init.kaiming_normal_(self.bilinear)

    def forward(self, example: dict[str, Tensor]) -> Tensor:
        """Score every residue pair; output ``[Nb, Ng]`` logits for one complex."""
        antibody = self.antibody(example["antibody_feats"], example["antibody_edges"])
        antigen = self.antigen(example["antigen_feats"], example["antigen_edges"])
        if self.bilinear is not None:
            return antibody @ self.bilinear @ antigen.t()
        return antibody @ antigen.t()


#: The reference calls an antigen residue an epitope when at least this many of its pairs
#: clear the edge cutoff (``num_edge_cutoff`` in AsEP's config).
MIN_EDGES = 3


def epitope_logits(pair_logits: Tensor, min_edges: int = MIN_EDGES) -> Tensor:
    """Reduce the pair matrix to one logit per antigen residue.

    The reference binarises an antigen node as an epitope when at least ``min_edges`` of
    its pairs exceed the edge cutoff. The continuous analogue of that rule is the
    ``min_edges``-th largest logit down the antibody axis: it crosses any threshold
    exactly when the rule fires. Taking the maximum instead would implement a
    one-edge rule, and a mean would let a residue touched by a single CDR residue be
    outvoted by all the ones it does not touch.

    An antibody with fewer than ``min_edges`` residues falls back to its smallest logit,
    which is the strictest statement available for that complex.
    """
    if pair_logits.ndim != 2:
        raise ValueError("pair_logits must be [antibody_residues, antigen_residues]")
    kept = min(max(min_edges, 1), pair_logits.shape[0])
    return pair_logits.topk(kept, dim=0, largest=True).values[-1]


def walle_loss(
    pair_logits: Tensor,
    pair_labels: Tensor,
    positive_weight: float = 100.0,
    sum_weight: float = 3.942821556421417e-4,
    expected_edges: float = 40.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """The reference objective: weighted pair cross-entropy plus an edge-count penalty.

    ``positive_weight`` is the reference's ``pos_weight`` of 100, which is what makes a
    matrix that is well over 99% negative trainable at all. The second term pulls the
    expected number of predicted contacts toward ``expected_edges``; the reference uses
    40, close to the 43.27 mean it measures over its training set.

    Output: total, the cross-entropy term and the count term, so all three can be logged.
    """
    targets = pair_labels.to(pair_logits.dtype)
    weight = torch.as_tensor(positive_weight, device=pair_logits.device, dtype=pair_logits.dtype)
    cross_entropy = nn.functional.binary_cross_entropy_with_logits(
        pair_logits, targets, pos_weight=weight, reduction="mean"
    )
    predicted_edges = torch.sigmoid(pair_logits).sum()
    count = (predicted_edges - expected_edges).pow(2)
    return cross_entropy + sum_weight * count, cross_entropy.detach(), count.detach()
