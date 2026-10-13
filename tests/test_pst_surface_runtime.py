"""Synthetic integration checks for the versioned batch-interface repair."""
import copy
from types import SimpleNamespace

import pytest
import torch

from gnn_extensions.asep_surface_models import SurfSurfaceModel
from gnn_extensions.pst_surface_experiment import state_digest, train
from gnn_extensions.pst_surface_runtime import install_batch_adapter
from gnn_extensions.surface_objectives import surface_loss
from test_asep_surface_models import encoder_class, surface_pair


@pytest.fixture
def adapter(monkeypatch):
    # Record the previous class state so unrelated tests are not modified.
    monkeypatch.setattr(SurfSurfaceModel, "forward_batch", None, raising=False)
    install_batch_adapter()
    return SurfSurfaceModel


def fixture_samples(surface_pair):
    first = copy.deepcopy(surface_pair)
    first["labels"]["coarse_y_g"] = torch.linspace(0., 1., len(first["ag_surface"]["patch_index"]))
    second = copy.deepcopy(first)
    second["id"] = "fixture2"
    second["x_g"] = second["x_g"]*.7+.3
    return [first, second]


def test_method_only_preserves_initial_parameters_and_single_forward(adapter, encoder_class, surface_pair):
    torch.manual_seed(7)
    original = SurfSurfaceModel(encoder_class, "baseline", 64).eval()
    before = state_digest(original)
    expected = original(surface_pair)
    assert install_batch_adapter() is SurfSurfaceModel
    assert before == state_digest(original)
    assert sum(p.numel() for p in original.parameters()) == 199723
    assert all(not key.startswith("base.") for key in original.state_dict())
    poisoned = dict(surface_pair, labels=object())
    actual = original.forward_batch([poisoned])[0]
    for key in ("node", "coarse", "contact"):
        torch.testing.assert_close(expected[key], actual[key], atol=2e-6, rtol=2e-5)


def test_batched_single_outputs_and_gradients(adapter, encoder_class, surface_pair):
    torch.set_num_threads(1)
    samples = fixture_samples(surface_pair)
    torch.manual_seed(7)
    sequential = SurfSurfaceModel(encoder_class, "baseline", 16).eval()
    batched = copy.deepcopy(sequential)
    single = [sequential(sample) for sample in samples]
    together = batched.forward_batch(samples)
    for expected, actual in zip(single, together):
        for key in ("node", "coarse", "contact"):
            torch.testing.assert_close(expected[key], actual[key], atol=2e-6, rtol=2e-5)
    torch.stack([surface_loss(out, sample["labels"]) for out, sample in zip(single, samples)]).mean().backward()
    torch.stack([surface_loss(out, sample["labels"]) for out, sample in zip(together, samples)]).mean().backward()
    for (_, left), (_, right) in zip(sequential.named_parameters(), batched.named_parameters()):
        if left.grad is None:
            assert right.grad is None
        else:
            torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=2e-4)


def test_frozen_train_complete_one_optimizer_step(adapter, encoder_class, surface_pair):
    torch.set_num_threads(1)
    samples = fixture_samples(surface_pair)
    args = SimpleNamespace(dim=16, lr=.001, weight_decay=.001, epochs=1, batch_size=8, eval_every=2)
    torch.manual_seed(7)
    initial = SurfSurfaceModel(encoder_class, "baseline", 16)
    before = state_digest(initial)
    model, run = train("graph", 7, {"train": samples, "val": samples}, encoder_class, args)
    assert run["initial_state_sha256"] == before
    assert state_digest(model) != before
    assert len(run["history"]) == 1 and run["best_epoch"] == 1
    assert 0 <= run["val"]["ap"] <= 1
    assert all(torch.isfinite(tensor).all() for tensor in model.state_dict().values())
