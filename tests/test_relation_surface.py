"""Behavioral controls for sequence-relation-aware surface refinement."""
import copy

import pytest
import torch

from gnn_extensions.geometry_surface import GeometrySurfaceModel, DistanceMessage, GeometryResidual
from gnn_extensions.relation_surface import RelationSurfaceModel, RelationDistanceMessage, RelationGeometryResidual, VARIANTS
from gnn_extensions.sequence_annotations import sequence_relations
from test_asep_surface_models import encoder_class, surface_pair
from test_asep_surface_batch import varied_samples


def annotated(sample):
    result = copy.deepcopy(sample)
    result["seqpos_g"] = torch.arange(len(result["x_g"]))*2
    result["chain_g"] = torch.zeros(len(result["x_g"]), dtype=torch.long)
    return result


@pytest.mark.parametrize("neighbor", [False, True])
def test_relation_banks_initially_equal_common_geometry_and_all_receive_gradient(neighbor):
    torch.manual_seed(83)
    common = DistanceMessage(8, neighbor_features=neighbor)
    relation = RelationDistanceMessage(common)
    h, radial = torch.randn(4, 8), torch.randn(6, 8)
    edges = torch.tensor([[0, 1, 2, 0, 1, 3], [3, 2, 1, 2, 3, 0]])
    kinds = torch.tensor([0, 1, 2, 0, 1, 2])
    expected, actual = common(h, edges, radial), relation(h, edges, radial, kinds)
    torch.testing.assert_close(expected, actual)
    actual.square().sum().backward()
    assert all(bank[0].weight.grad.abs().sum() > 0 for bank in relation.messages)
    with torch.no_grad():
        relation.messages[1][0].weight.add_(.5)
    assert not torch.allclose(expected, relation(h, edges, radial, kinds))


@pytest.mark.parametrize("variant", VARIANTS)
def test_relation_batch_labels_isolation_gradient_and_common_initialization(encoder_class, surface_pair, variant):
    torch.manual_seed(41)
    model = RelationSurfaceModel(encoder_class, variant, dim=16).eval()
    torch.manual_seed(41)
    common = GeometrySurfaceModel(encoder_class, variant.replace("relation", "geometry"), dim=16).eval()
    data = [annotated(sample) for sample in varied_samples(surface_pair)]
    expected = model.forward_batch(data)
    for sample, output in zip(data, expected):
        torch.testing.assert_close(output["node"], model(sample)["node"], atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(output["node"], common(sample)["node"], atol=3e-6, rtol=3e-6)
    changed = copy.deepcopy(data)
    for sample in changed:
        del sample["labels"]
    changed[1]["x_g"] *= 100
    torch.testing.assert_close(expected[0]["node"], model.forward_batch(changed)[0]["node"])
    sum(output["node"].square().mean() for output in expected).backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_relation_control_has_identical_modules_but_no_neighbor_features(encoder_class):
    graph = RelationSurfaceModel(encoder_class, "relation_graph", dim=16)
    control = RelationSurfaceModel(encoder_class, "relation_control", dim=16)
    assert graph.state_dict().keys() == control.state_dict().keys()
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in control.parameters())
    control.load_state_dict(graph.state_dict())
    h, radial = torch.randn(3, 16), torch.randn(2, 8)
    edges, kinds = torch.tensor([[0, 2], [1, 1]]), torch.tensor([1, 0])
    changed = h.clone()
    changed[0] *= 100
    before = control.refiner.layers[0](h, edges, radial, kinds)
    after = control.refiner.layers[0](changed, edges, radial, kinds)
    torch.testing.assert_close(before[1], after[1])
    assert not torch.allclose(graph.refiner.layers[0](h, edges, radial, kinds)[1],
                              graph.refiner.layers[0](changed, edges, radial, kinds)[1])


def test_relation_refiner_is_rigid_and_permutation_equivariant():
    torch.manual_seed(29)
    layer = RelationGeometryResidual(GeometryResidual(16))
    residue, context, pos = torch.randn(7, 16), torch.randn(7, 16), torch.randn(7, 3)
    edges = torch.stack([torch.arange(7), torch.roll(torch.arange(7), 1)])
    sequence = torch.tensor([0, 1, 3, 9, 10, 20, 21])
    chains = torch.zeros(7, dtype=torch.long)
    relations = sequence_relations(sequence, chains, edges)
    expected = layer(residue, context, pos, edges, relations)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3))
    torch.testing.assert_close(expected, layer(residue, context, pos@rotation+9, edges, relations), atol=2e-6, rtol=2e-6)
    permutation = torch.randperm(7)
    inverse = torch.argsort(permutation)
    newedges = inverse[edges]
    newrelations = sequence_relations(sequence[permutation], chains[permutation], newedges)
    actual = layer(residue[permutation], context[permutation], pos[permutation], newedges, newrelations)
    torch.testing.assert_close(expected[permutation], actual)


def test_relation_metadata_validation(encoder_class, surface_pair):
    model = RelationSurfaceModel(encoder_class, "relation_graph", dim=16)
    sample = annotated(surface_pair)
    sample["seqpos_g"] = sample["seqpos_g"][:-1]
    with pytest.raises(ValueError, match="metadata"):
        model(sample)
