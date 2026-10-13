from pathlib import Path

import pytest
import torch
from torch_geometric.nn import MessagePassing

from gnn_extensions.gearnet_pyg import (AA, GearGraph, GearNetEdge, GeometricRelationalGraphConv,
    build_graph, compact_record, spatial_line_graph)
from gnn_extensions.gearnet_reference_equations import reference_graph, reference_model


def fixture_graph():
    generator = torch.Generator().manual_seed(121)
    positions = torch.randn(18, 3, generator=generator)*3.
    pairs = (torch.cdist(positions, positions) < 10.).nonzero().T
    pairs = pairs[:, pairs[0] != pairs[1]]
    return build_graph(AA[:18], positions, pairs, pairs), pairs


def test_compact_resolved_mapping_preserves_selected_order_and_ignores_labels():
    backbone = torch.randn(5, 4, 3)
    backbone[1, 1] = float("nan")
    backbone[2, 3] = float("nan")  # OnlyCA is needed by GearNet.
    record = dict(sequence_g="GASPV", backbone_g=backbone, node_seqindex_g=torch.tensor([4, 0, 2]),
                  labels=object(), backbone_b=object())
    result = compact_record(record)
    assert result["sequence"] == "GSPV"
    assert torch.equal(result["full_seqindex"], torch.tensor([0, 2, 3, 4]))
    assert torch.equal(result["selected_compact"], torch.tensor([3, 0, 1]))
    record["node_seqindex_g"] = torch.tensor([1])
    with pytest.raises(ValueError, match="observed"):
        compact_record(record)


def test_source_graph_edge_features_line_graph_and_relations_match():
    graph, pairs = fixture_graph()
    namespace, reference = reference_graph(graph, pairs, pairs)
    assert torch.equal(graph.edge_list, reference.edge_list)
    assert torch.equal(graph.edge_feature, reference.edge_feature)
    assert graph.node_feature.shape == (18, 21) and graph.edge_feature.shape[1] == 59
    self_edges = graph.edge_list[graph.edge_list[:, 0] == graph.edge_list[:, 1]]
    assert len(self_edges) == 18 and self_edges[:, 2].eq(2).all()
    for relation in (5, 6):
        edges = graph.edge_list[graph.edge_list[:, 2] == relation]
        assert (edges[:, 0]-edges[:, 1]).abs().ge(5).all()
    actual = spatial_line_graph(graph)
    expected = namespace["SpatialLineGraph"](8)(reference)
    assert torch.equal(actual.edge_list, expected.edge_list)
    assert torch.equal(actual.node_feature, expected.node_feature)


def test_pretrained_all_six_layers_and_state_keys_match_source():
    root = Path(__file__).resolve().parents[1]
    weights = root/"tmp/pretrained/mc_gearnet_edge.pth"
    if not weights.exists():
        pytest.skip("Official GearNet checkpoint unavailable")
    torch.set_num_threads(1)
    graph, pairs = fixture_graph()
    namespace, reference = reference_graph(graph, pairs, pairs)
    model, expected = GearNetEdge().eval(), reference_model(namespace).eval()
    state = torch.load(weights, weights_only=True, map_location="cpu")
    assert set(model.state_dict()) == set(expected.state_dict()) == set(state)
    model.load_state_dict(state)
    expected.load_state_dict(state)
    node_states, edge_states, fused_calls = [], [], []
    for layer in expected.batch_norms:
        layer.register_forward_hook(lambda _, args, output: node_states.append(output))
    for layer in expected.edge_layers:
        layer.register_forward_hook(lambda _, args, output: edge_states.append(output))
    for layer in list(model.layers)+list(model.edge_layers):
        assert isinstance(layer, MessagePassing)
        layer.register_message_and_aggregate_forward_hook(lambda *args: fused_calls.append(True))
    with torch.no_grad():
        target = expected(reference, reference.node_feature)
        actual, states = model(graph, return_states=True)
    assert len(fused_calls) == 12
    for (node, edge), source_node, source_edge in zip(states, node_states, edge_states):
        torch.testing.assert_close(node, source_node, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(edge, source_edge, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual, target["node_feature"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual.sum(0)[None], target["graph_feature"], atol=1e-5, rtol=1e-5)


def test_trainable_relational_layer_gradient_matches_source():
    graph, pairs = fixture_graph()
    namespace, reference = reference_graph(graph, pairs, pairs)
    torch.manual_seed(122)
    source = namespace["GeometricRelationalGraphConv"](5, 7, 7, batch_norm=True).double().eval()
    actual = GeometricRelationalGraphConv(5, 7, 7).double().eval()
    actual.load_state_dict(source.state_dict())
    graph.edge_weight = reference.edge_weight = graph.edge_weight.double()
    x = torch.randn(graph.num_node, 5, dtype=torch.float64, requires_grad=True)
    copy = x.detach().clone().requires_grad_(True)
    a, b = actual(graph, x), source(reference, copy)
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    a.square().sum().backward()
    b.square().sum().backward()
    torch.testing.assert_close(x.grad, copy.grad, atol=1e-9, rtol=1e-9)
    target_parameters = dict(source.named_parameters())
    for name, left in actual.named_parameters():
        torch.testing.assert_close(left.grad, target_parameters[name].grad, atol=1e-9, rtol=1e-9)


def test_single_residue_sequence_self_edge_and_dimension_guards():
    empty = torch.empty((2, 0), dtype=torch.long)
    graph = build_graph("G", torch.zeros(1, 3), empty, empty)
    assert torch.equal(graph.edge_list, torch.tensor([[0, 0, 2]]))
    with pytest.raises(ValueError, match="noncanonical"):
        build_graph("X", torch.zeros(1, 3), empty, empty)
    with pytest.raises(ValueError, match="aligned"):
        build_graph("GG", torch.zeros(1, 3), empty, empty)
