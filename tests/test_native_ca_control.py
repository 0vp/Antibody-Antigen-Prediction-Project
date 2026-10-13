"""Matched modality control capacity, weight transfer and behavior."""
import copy

import torch
from torch.nn import functional as F

from gnn_extensions.native_ca import native_ca_features
from gnn_extensions.native_ca_control import build_model
from test_native_ca import sample


def test_parameter_and_common_weight_match():
    graph = build_model("hybrid_graph", 7, 16)
    control = build_model("hybrid_control", 7, 16)
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in control.parameters())
    common = graph.state_dict()
    for key, value in control.state_dict().items():
        if key in common:
            torch.testing.assert_close(value, common[key], rtol=0, atol=0)
    for partner in ("b", "g"):
        for source, target in zip(getattr(graph, "local_"+partner), getattr(control, "local_"+partner)):
            d = graph.dim
            torch.testing.assert_close(target.linear.weight[:, :d], source.lin_r.weight, rtol=0, atol=0)
            torch.testing.assert_close(target.linear.weight[:, d:], source.lin_l.weight, rtol=0, atol=0)
            torch.testing.assert_close(target.linear.bias, source.lin_l.bias, rtol=0, atol=0)
            x = torch.randn(4, d)
            expected = F.linear(x, source.lin_r.weight)+F.linear(F.silu(x), source.lin_l.weight, source.lin_l.bias)
            torch.testing.assert_close(target(x), expected)


def test_control_edges_ignored_after_identical_native_feature_construction():
    control = build_model("hybrid_control", 7, 16).eval()
    value = sample()
    for partner in ("b", "g"):
        value[f"native_ca_{partner}"] = native_ca_features(value, partner)
    changed = copy.deepcopy(value)
    changed["edge_index_b"] = changed["edge_index_g"] = torch.empty(2, 0, dtype=torch.long)
    torch.testing.assert_close(control(value)["node"], control(changed)["node"], rtol=0, atol=0)
    control(value)["node"].square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in control.parameters())


def test_control_batch_equivalence():
    model = build_model("hybrid_control", 17, 16).eval()
    values = [sample(), sample(5, 3)]
    actual = model.forward_batch(values)
    for value, output in zip(values, actual):
        torch.testing.assert_close(model(value)["node"], output["node"], atol=1e-6, rtol=1e-5)
