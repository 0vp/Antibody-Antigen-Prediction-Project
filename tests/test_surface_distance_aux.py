import copy

import torch

from gnn_extensions.geometry_surface import GeometrySurfaceModel
from gnn_extensions.surface_distance_aux import SurfaceDistanceModel
from gnn_extensions.distance_aux import balanced_distance_loss
from test_asep_surface_models import encoder_class, surface_pair
from test_asep_surface_batch import varied_samples


def test_surface_auxiliary_targets_never_enter_inference_and_node_architecture_is_retained(encoder_class, surface_pair):
    torch.manual_seed(12)
    model = SurfaceDistanceModel(encoder_class, dim=16)
    ordinary = GeometrySurfaceModel(encoder_class, dim=16)
    ordinary.load_state_dict({key: value for key, value in model.state_dict().items() if key in ordinary.state_dict()})
    model.eval()
    expected = ordinary(surface_pair)["node"]
    actual = model(surface_pair)
    torch.testing.assert_close(actual["node"], expected, atol=3e-6, rtol=3e-6)
    assert "distance" not in actual
    altered = copy.deepcopy(surface_pair)
    altered["labels"]["distance"] = torch.randint(5, (3, 8))
    torch.testing.assert_close(model(altered)["node"], actual["node"])


def test_auxiliary_supervision_reaches_graph_and_both_partners_without_batch_leaks(encoder_class, surface_pair):
    torch.manual_seed(23)
    model = SurfaceDistanceModel(encoder_class, dim=16).train()
    samples = varied_samples(surface_pair)
    outputs = model.forward_batch(samples)
    loss = sum(balanced_distance_loss(output["distance"], torch.randint(5, output["distance"].shape[:2]))
               for output in outputs)
    loss.backward()
    assert model.refiner.layers[0].message[0].weight.grad.abs().sum() > 0
    assert model.base.residue_b[0].weight.grad.abs().sum() > 0
    assert model.base.residue_g[0].weight.grad.abs().sum() > 0
    for sample, output in zip(samples, outputs):
        torch.testing.assert_close(model(sample)["distance"], output["distance"], atol=4e-6, rtol=4e-6)
