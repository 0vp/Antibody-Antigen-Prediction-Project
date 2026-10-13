import copy

import pytest
import torch

from gnn_extensions.mpnn_surface import MPNNSurfaceModel, VARIANTS
from gnn_extensions.asep_surface_models import SurfSurfaceModel
from test_asep_surface_models import encoder_class, surface_pair
from test_asep_surface_batch import varied_samples


@pytest.mark.parametrize("variant", VARIANTS)
def test_structural_transfer_batches_labels_and_feature_use(encoder_class, surface_pair, variant):
    torch.manual_seed(881)
    model = MPNNSurfaceModel(encoder_class, variant, dim=16).eval()
    samples = varied_samples(surface_pair)
    for sample in samples:
        for kind in ("pretrained", "random"):
            sample[f"mpnn_{kind}"] = torch.randn(len(sample["x_g"]), 129)
    expected = model.forward_batch(samples)
    for sample, output in zip(samples, expected):
        torch.testing.assert_close(model(sample)["node"], output["node"], atol=3e-6, rtol=3e-6)
    changed = copy.deepcopy(samples)
    changed[0]["labels"] = {"poison": float("nan")}
    for kind in ("pretrained", "random"):
        changed[1][f"mpnn_{kind}"] *= 25.
    actual = model.forward_batch(changed)
    torch.testing.assert_close(expected[0]["node"], actual[0]["node"])
    for sample in changed:
        for kind in ("pretrained", "random"):
            sample[f"mpnn_{kind}"] = torch.randn_like(sample[f"mpnn_{kind}"])
    altered = model.forward_batch(changed)
    if variant in ("baseline", "capacity"):
        torch.testing.assert_close(expected[0]["node"], altered[0]["node"])
    else:
        assert not torch.allclose(expected[0]["node"], altered[0]["node"])
    sum(output["node"].square().mean() for output in expected).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if variant != "baseline":
        assert model.fusion[0].weight.grad.abs().sum() > 0


def test_equal_heads_and_zero_gate_exact_baseline(encoder_class, surface_pair):
    models = [MPNNSurfaceModel(encoder_class, variant, 16) for variant in ("capacity", "random", "pretrained")]
    for model in models[1:]:
        model.load_state_dict(models[0].state_dict())
    assert len({sum(p.numel() for p in model.parameters()) for model in models}) == 1
    sample = copy.deepcopy(surface_pair)
    sample["mpnn_pretrained"] = torch.randn(len(sample["x_g"]), 129)
    pretrained = models[-1]
    baseline = SurfSurfaceModel(encoder_class, "baseline", 16)
    baseline.load_state_dict(pretrained.base.state_dict())
    with torch.no_grad():
        pretrained.gate.zero_()
    torch.testing.assert_close(baseline(sample)["node"], pretrained(sample)["node"], atol=2e-6, rtol=2e-6)
