"""Bipartite source-feature causality, supervision boundary and batch behavior."""
import copy

import pytest
import torch

from gnn_extensions.interpolation_surface import BipartiteVectorInterpolation, InterpolationSurfaceModel, VARIANTS
from gnn_extensions.geometry_surface import GeometrySurfaceModel
from test_asep_surface_models import encoder_class, surface_pair
from test_asep_surface_batch import varied_samples


def test_control_has_no_source_feature_choice_but_uses_geometry():
    torch.manual_seed(62)
    control = BipartiteVectorInterpolation(8, neighbor_features=False)
    graph = BipartiteVectorInterpolation(8, neighbor_features=True)
    graph.load_state_dict(control.state_dict())
    residue, context = torch.randn(5, 8), torch.randn(5, 8)
    pos, centers, patches = torch.randn(5, 3), torch.randn(4, 3), torch.randn(4, 8)
    expected_control = control(residue, context, pos, centers, patches)
    expected_graph = graph(residue, context, pos, centers, patches)
    changed = patches*7+3
    assert torch.equal(expected_control, control(residue, context, pos, centers, changed))
    assert not torch.allclose(expected_graph, graph(residue, context, pos, centers, changed))
    assert not torch.allclose(expected_control, control(residue, context, pos, centers*3, patches))


def test_bipartite_permutations_and_rigid_transform():
    torch.manual_seed(91)
    layer = BipartiteVectorInterpolation(16)
    residue, context, pos = torch.randn(7, 16), torch.randn(7, 16), torch.randn(7, 3)
    centers, patches = torch.randn(5, 3), torch.randn(5, 16)
    expected = layer(residue, context, pos, centers, patches)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3))
    torch.testing.assert_close(expected, layer(residue, context, pos@rotation+10, centers@rotation+10, patches), atol=2e-6, rtol=2e-6)
    row, column = torch.randperm(7), torch.randperm(5)
    actual = layer(residue[row], context[row], pos[row], centers[column], patches[column])
    torch.testing.assert_close(expected[row], actual)


@pytest.mark.parametrize("variant", VARIANTS)
def test_labels_batch_isolation_single_and_active_gradients(encoder_class, surface_pair, variant):
    torch.manual_seed(42)
    model = InterpolationSurfaceModel(encoder_class, variant, dim=16).eval()
    data = varied_samples(surface_pair)
    expected = model.forward_batch(data)
    changed = copy.deepcopy(data)
    for sample in changed:
        sample["labels"] = object()
    changed[1]["x_g"] = torch.randn_like(changed[1]["x_g"])*100
    actual = model.forward_batch(changed)
    torch.testing.assert_close(expected[0]["node"], actual[0]["node"])
    singles = [model(sample) for sample in data]
    for before, after in zip(expected, singles):
        torch.testing.assert_close(before["node"], after["node"], atol=3e-6, rtol=3e-6)
    sum(out["node"].square().mean()+out["coarse"].square().mean() for out in expected).backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    if model.interpolation is not None:
        for module in (model.interpolation.query, model.interpolation.key, model.interpolation.value,
                       model.interpolation.score[0], model.interpolation.geometry[0]):
            assert module.weight.grad.abs().sum() > 0


def test_matched_parameters_and_exact_baseline_zero_gate(encoder_class, surface_pair):
    torch.manual_seed(73)
    graph = InterpolationSurfaceModel(encoder_class, "interpolation_graph", dim=16)
    control = InterpolationSurfaceModel(encoder_class, "interpolation_control", dim=16)
    control.load_state_dict(graph.state_dict())
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in control.parameters())
    assert graph.state_dict().keys() == control.state_dict().keys()
    baseline = GeometrySurfaceModel(encoder_class, "baseline", dim=16)
    baseline.base.load_state_dict(graph.base.state_dict())
    expected = baseline(surface_pair)
    assert torch.equal(expected["coarse"], graph(surface_pair)["coarse"])
    with torch.no_grad():
        graph.interpolation.gate.zero_()
    actual = graph(surface_pair)
    assert torch.equal(expected["node"], actual["node"])
    assert torch.equal(expected["coarse"], actual["coarse"])
