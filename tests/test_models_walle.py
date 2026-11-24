"""The WALLE baseline: GCN normalisation, bipartite decoding and its objective."""

import pytest
import torch

from models.walle import (
    GraphConvolution,
    Walle,
    WalleTower,
    epitope_logits,
    normalized_adjacency,
    walle_loss,
)


def symmetric_edges(pairs: list[tuple[int, int]]) -> torch.Tensor:
    """Both directions of every pair, as the reference's stored adjacency holds."""
    source = [a for a, _ in pairs] + [b for _, b in pairs]
    target = [b for _, b in pairs] + [a for a, _ in pairs]
    return torch.tensor([source, target])


def dense_normalized(edges: torch.Tensor, nodes: int) -> torch.Tensor:
    """D^-1/2 (A + I) D^-1/2 built densely, as the definition states it."""
    adjacency = torch.zeros(nodes, nodes)
    for source, target in edges.t().tolist():
        if source != target:
            adjacency[source, target] = 1.0
    hat = adjacency + torch.eye(nodes)
    inverse = torch.diag(hat.sum(1).pow(-0.5))
    return inverse @ hat @ inverse


def test_propagation_matches_the_dense_definition():
    """The sparse path must equal D^-1/2 (A + I) D^-1/2 X W exactly."""
    torch.manual_seed(0)
    nodes = 7
    edges = symmetric_edges([(0, 1), (1, 2), (2, 3), (4, 5), (3, 6)])
    features = torch.randn(nodes, 5)
    layer = GraphConvolution(5, 4)
    expected = dense_normalized(edges, nodes) @ layer.linear(features)
    index, weight = normalized_adjacency(edges, nodes)
    assert torch.allclose(layer(features, index, weight), expected, atol=1.0e-6)


def test_an_existing_diagonal_is_not_double_counted():
    """The reference's adjacency already has a diagonal; A + I must stay A + I."""
    torch.manual_seed(1)
    nodes = 5
    base = symmetric_edges([(0, 1), (1, 2), (3, 4)])
    with_diagonal = torch.cat([base, torch.tensor([[1], [1]])], dim=1)
    features = torch.randn(nodes, 3)
    layer = GraphConvolution(3, 3)
    plain = layer(features, *normalized_adjacency(base, nodes))
    diagonal = layer(features, *normalized_adjacency(with_diagonal, nodes))
    assert torch.allclose(plain, diagonal, atol=1.0e-6)


def test_an_isolated_node_stays_finite():
    """A residue with no neighbour still has its own self-loop."""
    index, weight = normalized_adjacency(torch.empty(2, 0, dtype=torch.long), 4)
    assert index.shape == (2, 4)
    assert torch.allclose(weight, torch.ones(4))


def test_an_edge_outside_the_graph_is_rejected():
    with pytest.raises(ValueError, match="outside the graph"):
        normalized_adjacency(torch.tensor([[0, 9], [9, 0]]), 3)


def test_tower_projects_through_two_convolutions():
    """The projection to 128 is the first convolution, so there are exactly two."""
    tower = WalleTower(1280, hidden=128, out_features=64)
    convolutions = [m for m in tower.modules() if isinstance(m, GraphConvolution)]
    assert len(convolutions) == 2
    assert convolutions[0].linear.in_features == 1280
    assert convolutions[0].linear.out_features == 128
    assert convolutions[1].linear.out_features == 64
    out = tower(torch.randn(6, 1280), symmetric_edges([(0, 1), (2, 3)]))
    assert out.shape == (6, 64)


def test_the_towers_do_not_share_weights():
    """Two independent encoders, which is what makes this a two-tower model."""
    model = Walle(64, 64)
    antibody = {name for name, _ in model.antibody.named_parameters()}
    assert antibody == {name for name, _ in model.antigen.named_parameters()}
    for (_, left), (_, right) in zip(
        model.antibody.named_parameters(), model.antigen.named_parameters(), strict=True
    ):
        assert left is not right


def test_decoder_scores_every_residue_pair():
    model = Walle(32, 32)
    example = {
        "antibody_feats": torch.randn(11, 32),
        "antibody_edges": symmetric_edges([(0, 1)]),
        "antigen_feats": torch.randn(23, 32),
        "antigen_edges": symmetric_edges([(0, 2)]),
    }
    pair = model(example)
    assert pair.shape == (11, 23)
    assert torch.isfinite(pair).all()


def test_node_readout_is_the_kth_largest_pair():
    """The continuous analogue of "at least k edges clear the cutoff"."""
    pair = torch.tensor([[5.0, 1.0], [4.0, 0.0], [3.0, -1.0], [2.0, -2.0]])
    assert epitope_logits(pair, 3).tolist() == [3.0, -1.0]
    assert epitope_logits(pair, 1).tolist() == [5.0, 1.0]


def test_node_readout_handles_a_short_antibody():
    """Fewer antibody residues than k must not raise; the strictest value is used."""
    assert epitope_logits(torch.tensor([[7.0, 2.0]]), 3).tolist() == [7.0, 2.0]


def test_node_readout_rejects_a_non_matrix():
    with pytest.raises(ValueError, match="pair_logits"):
        epitope_logits(torch.zeros(4))


def test_loss_weights_positives_far_above_negatives():
    """pos_weight 100 is what makes a >99% negative matrix trainable."""
    logits = torch.zeros(4, 5)
    one_positive = torch.zeros(4, 5, dtype=torch.bool)
    one_positive[0, 0] = True
    _, weighted, _ = walle_loss(logits, one_positive, sum_weight=0.0)
    _, unweighted, _ = walle_loss(logits, one_positive, positive_weight=1.0, sum_weight=0.0)
    assert weighted > unweighted


def test_edge_count_term_pulls_toward_the_expected_total():
    """The regulariser is minimised when the predicted contact count matches."""
    labels = torch.zeros(4, 5, dtype=torch.bool)
    # 20 cells at probability 0.5 predict 10 edges.
    _, _, near = walle_loss(torch.zeros(4, 5), labels, expected_edges=10.0)
    _, _, far = walle_loss(torch.zeros(4, 5), labels, expected_edges=100.0)
    assert near == pytest.approx(0.0, abs=1.0e-4)
    assert far > near


def test_loss_is_differentiable_through_both_towers():
    torch.manual_seed(2)
    model = Walle(16, 16)
    example = {
        "antibody_feats": torch.randn(5, 16),
        "antibody_edges": symmetric_edges([(0, 1), (2, 3)]),
        "antigen_feats": torch.randn(7, 16),
        "antigen_edges": symmetric_edges([(0, 1)]),
    }
    total, _, _ = walle_loss(model(example), torch.rand(5, 7) < 0.2)
    total.backward()
    assert all(p.grad is not None for p in model.antibody.parameters())
    assert all(p.grad is not None for p in model.antigen.parameters())
