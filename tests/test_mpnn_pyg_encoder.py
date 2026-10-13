import copy
from pathlib import Path

import pytest
import torch

from gnn_extensions.mpnn_features import encode_backbone, load_encoders
from gnn_extensions.mpnn_pyg_encoder import PyGBackboneEncoder, PyGEncLayer


@pytest.fixture(scope="module")
def reference():
    root = Path(__file__).resolve().parents[1]/"tmp/reference-proteinmpnn"
    weights = root/"vanilla_model_weights/v_48_020.pt"
    if not weights.exists():
        pytest.skip("Official ProteinMPNN reference weights unavailable")
    torch.set_num_threads(1)
    return load_encoders(root, weights)


@pytest.mark.parametrize("batch", [1, 2])
def test_three_layer_packed_node_and_edge_parity(reference, batch):
    module, models = reference
    model = models["pretrained"]
    pyg = PyGBackboneEncoder(model)
    generator = torch.Generator().manual_seed(114)
    coordinates = torch.randn(batch, 61, 4, 3, generator=generator).cumsum(1)
    mask = torch.ones(batch, 61)
    mask[:, [8, 25, 60]] = 0
    position = torch.arange(61)[None].expand(batch, -1)
    chain = torch.ones_like(position)
    with torch.no_grad():
        edges, index = model.features(coordinates, mask, position, chain)
        nodes = torch.zeros(batch, 61, 128)
        edges = model.W_e(edges)
        attend = module.gather_nodes(mask[..., None], index).squeeze(-1)*mask[..., None]
        actual_nodes, actual_edges, actual_index, states = pyg.encode_packed(
            coordinates, mask, position, chain, return_states=True)
        assert torch.equal(index, actual_index)
        for layer, (pyg_nodes, pyg_edges) in zip(model.encoder_layers, states):
            nodes, edges = layer(nodes, edges, index, mask, attend)
            torch.testing.assert_close(nodes, pyg_nodes, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(edges, pyg_edges, atol=1e-5, rtol=1e-5)
            assert pyg_nodes[mask.eq(0)].eq(0).all()
        torch.testing.assert_close(nodes, actual_nodes, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(edges, actual_edges, atol=1e-5, rtol=1e-5)


def test_trainable_layer_gradient_and_state_parity(reference):
    module, _ = reference
    torch.manual_seed(118)
    reference_layer = module.EncLayer(16, 32, dropout=0.).double().eval()
    pyg = PyGEncLayer(reference_layer)
    assert set(reference_layer.state_dict()) == set(pyg.state_dict())
    nodes = torch.randn(2, 17, 16, dtype=torch.float64, requires_grad=True)
    edges = torch.randn(2, 17, 8, 16, dtype=torch.float64, requires_grad=True)
    index = torch.randint(17, (2, 17, 8))
    mask = torch.ones(2, 17, dtype=torch.float64)
    mask[:, [2, 11]] = 0
    attend = module.gather_nodes(mask[..., None], index).squeeze(-1)*mask[..., None]
    copied_nodes, copied_edges = (x.detach().clone().requires_grad_(True) for x in (nodes, edges))
    expected = reference_layer(nodes, edges, index, mask, attend)
    actual = pyg(copied_nodes, copied_edges, index, mask, attend)
    probes = [torch.randn_like(output) for output in expected]
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, atol=1e-11, rtol=1e-11)
    sum((output*probe).sum() for output, probe in zip(expected, probes)).backward()
    sum((output*probe).sum() for output, probe in zip(actual, probes)).backward()
    for left, right in ((nodes.grad, copied_nodes.grad), (edges.grad, copied_edges.grad)):
        torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-10)
    for (left_name, left), (right_name, right) in zip(reference_layer.named_parameters(), pyg.named_parameters()):
        assert left_name == right_name
        torch.testing.assert_close(left.grad, right.grad, atol=1e-10, rtol=1e-10)


def test_full_backbone_missing_atom_and_pose_parity(reference):
    module, models = reference
    generator = torch.Generator().manual_seed(119)
    backbone = torch.randn(58, 4, 3, generator=generator).cumsum(0)
    backbone[19, 3] = float("nan")
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    for reference_model in models.values():
        pyg = PyGBackboneEncoder(reference_model)
        with torch.no_grad():
            expected = encode_backbone(module, reference_model, backbone)
            actual = pyg(backbone)
            transformed = pyg(backbone@rotation+23.)
        torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(actual, transformed, atol=2e-4, rtol=2e-4)
        assert actual[19].eq(0).all()
        assert not actual.requires_grad
        assert len(pyg.encoder_layers) == 3
        assert not hasattr(pyg, "W_s") and not hasattr(pyg, "decoder_layers")
