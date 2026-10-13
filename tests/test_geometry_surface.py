"""Behavioral checks for the geometry residual and identical-module control."""
import copy

import pytest
import torch

from gnn_extensions.geometry_surface import GeometrySurfaceModel, GeometryResidual, DistanceMessage, VARIANTS
from gnn_extensions.asep_surface_models import SurfSurfaceModel
from test_asep_surface_models import encoder_class, surface_pair
from test_asep_surface_batch import varied_samples


@pytest.mark.parametrize("variant", VARIANTS)
def test_geometry_labels_batch_isolation_and_gradients(encoder_class, surface_pair, variant):
    torch.manual_seed(42)
    model = GeometrySurfaceModel(encoder_class, variant, dim=16).eval()
    data = varied_samples(surface_pair)
    expected = model.forward_batch(data)
    changed = copy.deepcopy(data)
    for sample in changed:
        sample.pop("labels")
    changed[1]["x_g"] = torch.randn_like(changed[1]["x_g"])*100
    actual = model.forward_batch(changed)
    torch.testing.assert_close(expected[0]["node"], actual[0]["node"])
    single = [model(sample) for sample in data]
    for before, after in zip(expected, single):
        torch.testing.assert_close(before["node"], after["node"], atol=3e-6, rtol=3e-6)
    sum(out["node"].square().mean()+out["coarse"].square().mean() for out in expected).backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    if model.refiner is not None:
        assert model.refiner.layers[0].message[0].weight.grad.abs().sum() > 0


def test_same_modules_parameters_and_exact_zero_gate_baseline(encoder_class, surface_pair):
    torch.manual_seed(73)
    graph = GeometrySurfaceModel(encoder_class, "geometry_graph", dim=16)
    control = GeometrySurfaceModel(encoder_class, "geometry_control", dim=16)
    control.load_state_dict(graph.state_dict())
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in control.parameters())
    assert graph.state_dict().keys() == control.state_dict().keys()
    baseline = SurfSurfaceModel(encoder_class, "baseline", dim=16)
    baseline.load_state_dict(graph.base.state_dict())
    with torch.no_grad():
        graph.refiner.residue_gate.zero_()
    expected, actual = baseline(surface_pair), graph(surface_pair)
    torch.testing.assert_close(expected["node"], actual["node"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(expected["coarse"], actual["coarse"], atol=1e-6, rtol=1e-6)


def test_geometry_refiner_permutation_and_rigid_transform():
    torch.manual_seed(91)
    layer = GeometryResidual(16)
    residue, context, pos = torch.randn(7, 16), torch.randn(7, 16), torch.randn(7, 3)
    edge = torch.stack([torch.arange(7), torch.roll(torch.arange(7), 1)])
    expected = layer(residue, context, pos, edge)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3))
    torch.testing.assert_close(expected, layer(residue, context, pos@rotation+10, edge), atol=2e-6, rtol=2e-6)
    permutation = torch.randperm(7)
    inverse = torch.argsort(permutation)
    actual = layer(residue[permutation], context[permutation], pos[permutation], inverse[edge])
    torch.testing.assert_close(expected[permutation], actual)


def test_control_excludes_neighbor_features_but_retains_distances():
    torch.manual_seed(62)
    control = DistanceMessage(8, neighbor_features=False)
    graph = DistanceMessage(8, neighbor_features=True)
    graph.load_state_dict(control.state_dict())
    h = torch.randn(3, 8)
    edge = torch.tensor([[0, 2], [1, 1]])
    radial = torch.randn(2, 8)
    changed = h.clone()
    changed[0] *= 100
    torch.testing.assert_close(control(h, edge, radial)[1], control(changed, edge, radial)[1])
    assert not torch.allclose(graph(h, edge, radial)[1], graph(changed, edge, radial)[1])
    assert not torch.allclose(control(h, edge, radial)[1], control(h, edge, radial+5)[1])
