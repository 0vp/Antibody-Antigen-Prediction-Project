import copy

import pytest
import torch

from gnn_extensions.link_surface import LinkSurfaceModel, link_loss
from test_asep_surface_models import encoder_class, surface_pair
from test_asep_surface_batch import varied_samples


def test_graph_control_same_size_and_zero_gate_preserves_node_output(encoder_class, surface_pair):
    torch.manual_seed(8)
    graph = LinkSurfaceModel(encoder_class, "link_graph", dim=16)
    control = LinkSurfaceModel(encoder_class, "link_control", dim=16)
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in control.parameters())
    expected = graph.base(surface_pair)
    actual = graph(surface_pair)
    torch.testing.assert_close(expected["node"], actual["node"], atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("variant", ["link_baseline", "link_control", "link_graph"])
def test_contact_inference_excludes_labels_and_keeps_batches_isolated(encoder_class, surface_pair, variant):
    torch.manual_seed(2)
    model = LinkSurfaceModel(encoder_class, variant, dim=16, initial_gate=.3).eval()
    samples = varied_samples(surface_pair)
    expected = model.forward_batch(samples)
    changed = copy.deepcopy(samples)
    for sample in changed:
        sample.pop("labels")
    changed[1]["x_b"] *= 100
    actual = model.forward_batch(changed)
    torch.testing.assert_close(expected[0]["node"], actual[0]["node"])
    assert not torch.allclose(expected[1]["node"], actual[1]["node"])
    for sample, out in zip(samples, expected):
        single = model(sample)
        torch.testing.assert_close(single["node"], out["node"], atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(single["contact"], out["contact"], atol=3e-6, rtol=3e-6)


def test_contact_supervision_updates_both_partners_and_handles_empty_positive_set():
    contact = torch.randn(4, 6, requires_grad=True)
    node = torch.randn(6, requires_grad=True)
    coarse = torch.randn(2, requires_grad=True)
    labels = {"y_g": torch.tensor([0., 1., 0., 1., 0., 0.]),
              "coarse_y_g": torch.tensor([.2, .3]), "edge_index_bg": torch.tensor([[0, 2], [1, 3]])}
    loss = link_loss(dict(contact=contact, node=node, coarse=coarse), labels)
    loss.backward()
    assert torch.isfinite(contact.grad).all()
    assert contact.grad[0, 1] < 0 and contact.grad[0, 0] > 0
    labels["edge_index_bg"] = torch.empty(2, 0, dtype=torch.long)
    assert torch.isfinite(link_loss(dict(contact=contact, node=node, coarse=coarse), labels))
