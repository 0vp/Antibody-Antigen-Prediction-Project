"""Shared baseline, active capacity control and label-blind native descriptors."""
import copy

import pytest
import torch

from gnn_extensions.geometry_surface import GeometrySurfaceModel
from gnn_extensions.native_ca import native_ca_features
from gnn_extensions.native_surface import NativeSurfaceModel, VARIANTS
from test_asep_surface_models import encoder_class, surface_pair
from test_asep_surface_batch import varied_samples


def data_with_aa(sample):
    copied = copy.deepcopy(sample)
    copied["onehot_g"] = torch.nn.functional.one_hot(torch.arange(len(copied["x_g"])) % 20, 20).float()
    return copied


@pytest.mark.parametrize("variant", VARIANTS)
def test_native_surface_label_boundary_batch_isolation_and_gradients(encoder_class, surface_pair, variant):
    torch.manual_seed(47)
    model = NativeSurfaceModel(encoder_class, variant, dim=16).eval()
    data = [data_with_aa(sample) for sample in varied_samples(surface_pair)]
    expected = model.forward_batch(data)
    changed = copy.deepcopy(data)
    for sample in changed:
        sample["labels"] = object()
    changed[1]["x_g"] *= 20
    torch.testing.assert_close(expected[0]["node"], model.forward_batch(changed)[0]["node"])
    for sample, output in zip(data, expected):
        torch.testing.assert_close(output["node"], model(sample)["node"], atol=3e-6, rtol=3e-6)
    sum(output["node"].square().mean()+output["coarse"].square().mean() for output in expected).backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    if model.native_refiner is not None:
        assert model.native_refiner.native[0].weight.grad.abs().sum() > 0
        assert model.native_refiner.correction[0].weight.grad.abs().sum() > 0


def test_native_same_modules_capacity_active_projection_and_zero_gate_baseline(encoder_class, surface_pair):
    torch.manual_seed(36)
    models = [NativeSurfaceModel(encoder_class, variant, dim=16) for variant in VARIANTS[2:]]
    assert len({sum(p.numel() for p in model.parameters()) for model in models}) == 1
    assert models[0].state_dict().keys() == models[1].state_dict().keys() == models[2].state_dict().keys()
    basis = models[0].native_refiner.capacity_basis
    torch.testing.assert_close(basis.T@basis, torch.eye(45), atol=1e-6, rtol=1e-6)
    for model in models:
        torch.testing.assert_close(model.native_refiner.capacity_basis, basis)
    baseline = GeometrySurfaceModel(encoder_class, "baseline", dim=16)
    sample = data_with_aa(surface_pair)
    for model in models:
        model.base.load_state_dict(baseline.base.state_dict())
        with torch.no_grad():
            model.native_refiner.residue_gate.zero_()
        torch.testing.assert_close(model(sample)["node"], baseline(sample)["node"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(model(sample)["coarse"], baseline(sample)["coarse"], atol=1e-6, rtol=1e-6)


def test_native_features_rigid_invariant_and_other_partner_and_labels_independent(surface_pair):
    sample = data_with_aa(surface_pair)
    expected = native_ca_features(sample, "g")
    changed = copy.deepcopy(sample)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3))
    changed["node_pos_g"] = changed["node_pos_g"]@rotation+15
    changed["ag_surface"]["pos"] = changed["ag_surface"]["pos"]@rotation+15
    changed["ag_surface"]["normal"] = changed["ag_surface"]["normal"]@rotation
    changed["labels"] = changed["ab_surface"] = changed["x_b"] = object()
    torch.testing.assert_close(expected, native_ca_features(changed, "g"), atol=4e-6, rtol=4e-6)


def test_native_hybrid_and_geometry_differ_without_additional_parameters(encoder_class, surface_pair):
    geometry = NativeSurfaceModel(encoder_class, "native_geometry", dim=16)
    hybrid = NativeSurfaceModel(encoder_class, "native_hybrid", dim=16)
    hybrid.load_state_dict(geometry.state_dict())
    sample = data_with_aa(surface_pair)
    assert not torch.allclose(geometry(sample)["node"], hybrid(sample)["node"])
    torch.testing.assert_close(geometry(sample)["coarse"], hybrid(sample)["coarse"])


def test_native_cached_feature_alignment_rejected(encoder_class, surface_pair):
    model = NativeSurfaceModel(encoder_class, "native_hybrid", dim=16)
    sample = data_with_aa(surface_pair)
    sample["native_ca_g"] = torch.zeros(len(sample["x_g"])-1, 45)
    with pytest.raises(ValueError, match="align"):
        model(sample)


def test_common_initialization_and_antigen_permutation(encoder_class, surface_pair):
    torch.manual_seed(72)
    baseline = GeometrySurfaceModel(encoder_class, "baseline", dim=16)
    for variant in VARIANTS:
        torch.manual_seed(72)
        model = NativeSurfaceModel(encoder_class, variant, dim=16)
        for key, value in baseline.base.state_dict().items():
            torch.testing.assert_close(model.base.state_dict()[key], value)
    sample = data_with_aa(surface_pair)
    model = NativeSurfaceModel(encoder_class, "native_hybrid", dim=16).eval()
    expected = model(sample)
    permutation = torch.randperm(len(sample["x_g"]))
    inverse = torch.argsort(permutation)
    changed = copy.deepcopy(sample)
    for key in ("x_g", "node_pos_g", "onehot_g"):
        changed[key] = changed[key][permutation]
    changed["edge_index_g"] = inverse[changed["edge_index_g"]]
    changed["ag_surface"]["owner"] = inverse[changed["ag_surface"]["owner"]]
    actual = model(changed)
    torch.testing.assert_close(actual["node"], expected["node"][permutation], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual["coarse"], expected["coarse"])
