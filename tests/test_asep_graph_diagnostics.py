import pytest
import torch

from gnn_extensions.asep_graph_diagnostics import summarize


def sample(identifier, labels, edges):
    return dict(id=identifier, labels={"y_g": torch.tensor(labels, dtype=torch.float32)},
                edge_index_g=torch.tensor(edges, dtype=torch.long).reshape(2, -1))


def test_macro_and_pooled_neighborhood_definitions_and_edge_counts():
    data = [sample("a", [1, 0], [[1, 0], [0, 1]]),
            sample("b", [1, 1, 1, 0], [[0, 1, 2, 3], [0, 1, 2, 3]])]
    result = summarize(data)
    assert result["macro_complex_means"]["epitope_prevalence"] == pytest.approx(.625)
    assert result["pooled_node_means"]["epitope_prevalence"] == pytest.approx(4/6)
    assert result["macro_complex_means"]["positive_neighbor_fraction_at_positive_targets"] == pytest.approx(.5)
    assert result["pooled_node_means"]["positive_neighbor_fraction_at_positive_targets"] == pytest.approx(.75)
    assert result["macro_complex_means"]["positive_targets_majority_negative_fraction"] == pytest.approx(.5)
    assert result["pooled_node_means"]["positive_targets_majority_negative_fraction"] == pytest.approx(.25)
    assert result["directed_edge_class_counts"] == dict(negative_to_negative=1, negative_to_positive=1,
                                                       positive_to_negative=1, positive_to_positive=3)
    assert result["counts"]["self_edge_columns"] == 4


def test_isolated_targets_are_counted_and_excluded_from_undefined_fractions():
    result = summarize([sample("a", [1, 0], [[], []])])
    assert result["counts"]["isolated_nodes"] == 2
    assert result["counts"]["isolated_positive_nodes"] == 1
    assert result["macro_complex_means"]["positive_neighbor_fraction_at_positive_targets"] is None
    assert result["pooled_node_means"]["positive_targets_majority_negative_fraction"] is None
