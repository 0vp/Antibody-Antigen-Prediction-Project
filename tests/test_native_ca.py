"""Native geometry invariance, supervision boundary and paired batch behavior."""
import copy

import pytest
import torch
from torch.nn import functional as F

from gnn_extensions.native_ca import NATIVE_DIM, VARIANTS, NativeCAPairModel, native_ca_features

torch.set_num_threads(2)


def sample(ng=11, nb=7):
    result = {"id": "fixture", "labels": {"y_g": torch.randint(0, 2, (ng,)).float()}}
    for partner, n, dim in (("b", nb, 512), ("g", ng, 480)):
        pos = torch.randn(n, 3)*4
        owner = torch.arange(max(1, n-2))
        result.update({f"node_pos_{partner}": pos, f"x_{partner}": torch.randn(n, dim),
                       f"onehot_{partner}": F.one_hot(torch.arange(n) % 20, 20).float(),
                       f"edge_index_{partner}": torch.stack([torch.arange(n), (torch.arange(n)+1) % n])})
        result["ab_surface" if partner == "b" else "ag_surface"] = {
            "owner": owner, "pos": pos[owner]+torch.randn(len(owner), 3)*.2,
            "normal": F.normalize(torch.randn(len(owner), 3), dim=-1),
            "x_native25": torch.randn(len(owner), 25)}
    return result


def test_native_invariant_and_label_blind():
    original = sample()
    changed = copy.deepcopy(original)
    changed["labels"] = object()
    for partner in ("b", "g"):
        rotation, _ = torch.linalg.qr(torch.randn(3, 3))
        shift = torch.randn(3)*20
        changed[f"node_pos_{partner}"] = original[f"node_pos_{partner}"]@rotation+shift
        key = "ab_surface" if partner == "b" else "ag_surface"
        changed[key]["pos"] = original[key]["pos"]@rotation+shift
        changed[key]["normal"] = original[key]["normal"]@rotation
        torch.testing.assert_close(native_ca_features(original, partner), native_ca_features(changed, partner),
                                   atol=2e-5, rtol=2e-5)


def test_native_singleton_no_edges_or_surface_points():
    value = sample(1, 1)
    value["edge_index_g"] = torch.empty(2, 0, dtype=torch.long)
    value["ag_surface"] = {"owner": torch.empty(0, dtype=torch.long), "pos": torch.empty(0, 3),
                           "normal": torch.empty(0, 3), "x_native25": torch.empty(0, 25)}
    features = native_ca_features(value, "g")
    assert features.shape == (1, NATIVE_DIM)
    assert torch.isfinite(features).all()
    assert torch.count_nonzero(features[:, 20:]) == 0


@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_equivalence_isolation_and_gradients(variant):
    torch.manual_seed(4)
    model = NativeCAPairModel(variant, dim=16).eval()
    samples = [sample(), sample(5, 3)]
    batch = model.forward_batch(samples)
    singles = [model(value) for value in samples]
    for one, two in zip(batch, singles):
        torch.testing.assert_close(one["node"], two["node"], atol=1e-6, rtol=1e-5)
    changed = copy.deepcopy(samples)
    changed[0] = sample(19, 15)
    torch.testing.assert_close(model.forward_batch(changed)[1]["node"], batch[1]["node"], atol=1e-6, rtol=1e-5)
    sum(out["node"].square().mean() for out in batch).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_native_control_parameter_match_and_edges_ignored_after_descriptors():
    graph, control = NativeCAPairModel("native_graph", 16), NativeCAPairModel("native_control", 16)
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in control.parameters())
    value = sample()
    for partner in ("b", "g"):
        value[f"native_ca_{partner}"] = native_ca_features(value, partner)
    changed = copy.deepcopy(value)
    changed["edge_index_g"] = torch.empty(2, 0, dtype=torch.long)
    torch.testing.assert_close(control(value)["node"], control(changed)["node"])
    assert not torch.allclose(graph(value)["node"], graph(changed)["node"])


def test_native_model_does_not_read_plm_or_labels():
    value = sample()
    model = NativeCAPairModel("native_graph", 16).eval()
    expected = model(value)["node"]
    value["x_b"] = value["x_g"] = value["labels"] = object()
    torch.testing.assert_close(expected, model(value)["node"])


def test_invalid_cross_sample_edge_rejected():
    value = sample()
    value["edge_index_g"][0, 0] = len(value["x_g"])
    with pytest.raises(ValueError, match="leaves"):
        NativeCAPairModel("plm_graph", 16)(value)
