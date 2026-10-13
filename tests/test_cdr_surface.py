"""All-CDR access, pair-specific feature selection, masking and common paths."""
import copy

import pytest
import torch

from gnn_extensions.cdr_surface import CDRSurfaceModel, DirectCDRContext, VARIANTS
from gnn_extensions.geometry_surface import GeometrySurfaceModel
from test_asep_surface_models import encoder_class, surface_pair
from test_asep_surface_batch import varied_samples


def test_pooled_control_discards_cdr_distribution_attention_retains_it():
    torch.manual_seed(91)
    pool = DirectCDRContext(16, individual_cdr=False)
    attention = DirectCDRContext(16, individual_cdr=True)
    attention.load_state_dict(pool.state_dict())
    residue, context, cdr = torch.randn(7, 16), torch.randn(7, 16), torch.randn(5, 16)
    changed = cdr.clone()
    delta = torch.randn(16)*3
    changed[0] += delta
    changed[1] -= delta
    torch.testing.assert_close(pool(residue, context, cdr, [7], [5]), pool(residue, context, changed, [7], [5]))
    assert not torch.allclose(attention(residue, context, cdr, [7], [5]), attention(residue, context, changed, [7], [5]))
    g, b = torch.randperm(7), torch.randperm(5)
    expected = attention(residue, context, cdr, [7], [5])
    actual = attention(residue[g], context[g], cdr[b], [7], [5])
    torch.testing.assert_close(expected[g], actual)


@pytest.mark.parametrize("variant", VARIANTS)
def test_labels_batch_isolation_single_and_gradients(encoder_class, surface_pair, variant):
    torch.manual_seed(42)
    model = CDRSurfaceModel(encoder_class, variant, dim=16).eval()
    data = varied_samples(surface_pair)
    expected = model.forward_batch(data)
    changed = copy.deepcopy(data)
    for sample in changed:
        sample["labels"] = object()
    changed[1]["x_b"] = torch.randn_like(changed[1]["x_b"])*20
    actual = model.forward_batch(changed)
    torch.testing.assert_close(expected[0]["node"], actual[0]["node"])
    for before, after in zip(expected, [model(sample) for sample in data]):
        torch.testing.assert_close(before["node"], after["node"], atol=3e-6, rtol=3e-6)
    sum(out["node"].square().mean()+out["coarse"].square().mean() for out in expected).backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    if model.cdr is not None:
        assert model.base.residue_b[0].weight.grad.abs().sum() > 0
        assert model.cdr.correction.weight.grad.abs().sum() > 0


def test_unowned_cdr_feature_cannot_reach_baseline_but_reaches_both_new_paths(encoder_class, surface_pair):
    data = copy.deepcopy(surface_pair)
    data["x_b"] = torch.cat([data["x_b"], torch.randn(1, 512)])
    data["node_pos_b"] = torch.cat([data["node_pos_b"], torch.randn(1, 3)])
    changed = copy.deepcopy(data)
    changed["x_b"][-1] *= 20
    for variant in VARIANTS:
        torch.manual_seed(7)
        model = CDRSurfaceModel(encoder_class, variant, dim=16).eval()
        before, after = model(data), model(changed)
        assert torch.equal(before["coarse"], after["coarse"])
        if variant == "baseline":
            assert torch.equal(before["node"], after["node"])
        else:
            assert not torch.allclose(before["node"], after["node"], atol=1e-7, rtol=1e-7)


def test_same_parameters_zero_gate_and_coarse_path(encoder_class, surface_pair):
    torch.manual_seed(73)
    graph = CDRSurfaceModel(encoder_class, "cdr_attention", dim=16)
    pool = CDRSurfaceModel(encoder_class, "cdr_pool", dim=16)
    pool.load_state_dict(graph.state_dict())
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in pool.parameters())
    baseline = GeometrySurfaceModel(encoder_class, "baseline", dim=16)
    baseline.base.load_state_dict(graph.base.state_dict())
    expected = baseline(surface_pair)
    assert torch.equal(expected["coarse"], graph(surface_pair)["coarse"])
    with torch.no_grad():
        graph.cdr.gate.zero_()
    actual = graph(surface_pair)
    assert torch.equal(expected["node"], actual["node"])
