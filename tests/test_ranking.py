"""Metric-limit, optimization and symmetry checks for per-protein Smooth-AP."""
import pytest
import torch
from sklearn.metrics import average_precision_score

from gnn_extensions.ranking import smooth_ap_loss


def test_shift_and_permutation_invariance():
    logits = torch.tensor([.3, -.7, .8, .2, -.1], dtype=torch.float64)
    labels = torch.tensor([1, 0, 0, 1, 0])
    expected = smooth_ap_loss(logits, labels)
    assert torch.allclose(expected, smooth_ap_loss(logits + 128., labels), atol=1e-12)
    permutation = torch.tensor([3, 0, 4, 1, 2])
    actual = smooth_ap_loss(logits[permutation], labels[permutation])
    assert torch.allclose(expected, actual, atol=1e-12)


@pytest.mark.parametrize("labels", [
    [1, 0, 1, 0, 1], [0, 0, 1, 1, 1], [1, 1, 1, 0, 0],
])
def test_sharp_smoothing_agrees_with_real_average_precision(labels):
    logits = torch.tensor([4., 3., 2., 1., 0.], dtype=torch.float64)
    labels = torch.tensor(labels)
    expected = 1 - average_precision_score(labels.numpy(), logits.numpy())
    actual = smooth_ap_loss(logits, labels, temperature=.01)
    assert float(actual) == pytest.approx(expected, abs=1e-12)


def test_gradient_promotes_positive_above_hard_negative():
    logits = torch.tensor([-.05, .05, -2.], requires_grad=True)
    labels = torch.tensor([1, 0, 0])
    loss = smooth_ap_loss(logits, labels)
    loss.backward()
    assert logits.grad[0] < 0  # gradient descent increases the positive score
    assert logits.grad[1] > 0  # and lowers the competing negative score
    assert logits.grad[1].abs() > logits.grad[2].abs()
    updated = logits.detach() - .2 * logits.grad
    assert updated[0] - updated[1] > logits[0] - logits[1]
    assert smooth_ap_loss(updated, labels) < loss.detach()


@pytest.mark.parametrize("labels", [[0, 0, 0], [1, 1, 1], []])
def test_uninformative_rankings_have_differentiable_zero_loss(labels):
    logits = torch.randn(len(labels), requires_grad=True)
    loss = smooth_ap_loss(logits, torch.tensor(labels))
    assert loss.item() == 0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize("temperature", [0., -1., float("inf"), float("nan")])
def test_invalid_temperature_rejected(temperature):
    with pytest.raises(ValueError, match="temperature"):
        smooth_ap_loss(torch.tensor([1., 0.]), torch.tensor([1, 0]), temperature)


def test_binary_shape_contract():
    with pytest.raises(ValueError, match="binary"):
        smooth_ap_loss(torch.tensor([1., 0.]), torch.tensor([1., .5]))
    with pytest.raises(ValueError, match="one-dimensional"):
        smooth_ap_loss(torch.ones(2, 1), torch.tensor([1, 0]))

