import torch

from gnn_extensions.propagation_surface import PropagationSurfaceModel
from test_asep_surface_models import encoder_class, surface_pair
from test_asep_surface_batch import varied_samples


def test_prediction_graph_adds_no_parameters_excludes_labels_and_keeps_batches_isolated(encoder_class, surface_pair):
    torch.manual_seed(5)
    baseline = PropagationSurfaceModel(encoder_class, "baseline", dim=16)
    graph = PropagationSurfaceModel(encoder_class, "propagate", dim=16)
    graph.load_state_dict(baseline.state_dict())
    assert sum(p.numel() for p in baseline.parameters()) == sum(p.numel() for p in graph.parameters())
    samples = varied_samples(surface_pair)
    expected = graph.forward_batch(samples)
    for sample, out in zip(samples, expected):
        sample.pop("labels")
        torch.testing.assert_close(graph(sample)["node"], out["node"], atol=3e-6, rtol=3e-6)
    samples[1]["x_g"] *= 100
    actual = graph.forward_batch(samples)
    torch.testing.assert_close(expected[0]["node"], actual[0]["node"])
    sum(out["node"].square().mean() for out in expected).backward()
    assert graph.base.fine_head[0].weight.grad.abs().sum() > 0
