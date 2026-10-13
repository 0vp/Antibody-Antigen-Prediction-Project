"""Auxiliary supervision remains outside inference and matches the base model."""
import copy

import pytest
import torch
from torch.nn import functional as F

from gnn_extensions.distance_aux import NativeCADistanceModel, balanced_distance_loss
from gnn_extensions.native_ca import NativeCAPairModel
from test_native_ca import sample


@pytest.mark.parametrize("variant", ("plm_graph", "native_graph", "hybrid_graph"))
def test_identical_base_logits_label_blind_and_batched(variant):
    torch.manual_seed(3)
    base = NativeCAPairModel(variant, 16).eval()
    model = NativeCADistanceModel(variant, 16).eval()
    model.load_state_dict(base.state_dict(), strict=False)
    samples = [sample(), sample(5, 3)]
    outputs = model.forward_batch(samples)
    for value, output in zip(samples, outputs):
        torch.testing.assert_close(output["node"], base(value)["node"], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(output["distance"], model(value)["distance"], atol=1e-6, rtol=1e-5)
        assert output["distance"].shape == (len(value["x_b"]), len(value["x_g"]), 5)
        changed = copy.deepcopy(value)
        changed["labels"] = changed["distance_target"] = changed["cross_distance"] = object()
        torch.testing.assert_close(output["distance"], model(changed)["distance"], atol=1e-6, rtol=1e-5)


def test_balancing_equal_present_class_mass():
    logits = torch.randn(2, 7, 5, requires_grad=True)
    target = torch.tensor([[0]*7, [1]*6+[4]], dtype=torch.uint8)
    per_pair = F.cross_entropy(logits.reshape(-1, 5), target.long().flatten(), reduction="none").reshape(2, 7)
    expected = torch.stack([per_pair[0].mean(), per_pair[1, :6].mean(), per_pair[1, 6]]).mean()
    actual = balanced_distance_loss(logits, target)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(logits.grad).all()


def test_auxiliary_gradient_and_intentionally_unused_zero_weight_head():
    model = NativeCADistanceModel("hybrid_graph", 16)
    output = model(sample())
    output["node"].square().mean().backward()
    assert model.distance_b.weight.grad is None
    model.zero_grad()
    output = model(sample())
    target = torch.randint(0, 5, output["distance"].shape[:2], dtype=torch.uint8)
    loss = output["node"].square().mean()+.2*balanced_distance_loss(output["distance"], target)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert model.distance_b.weight.grad.abs().sum() > 0


def test_invalid_supervision_rejected():
    with pytest.raises(ValueError, match="integer"):
        balanced_distance_loss(torch.randn(2, 3, 5), torch.zeros(2, 3))
    with pytest.raises(ValueError, match="align"):
        balanced_distance_loss(torch.randn(2, 3, 5), torch.zeros(2, 4, dtype=torch.uint8))
