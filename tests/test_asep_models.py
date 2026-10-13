"""Inference boundary, residue permutation and matched-supervision checks."""
import copy

import pytest
import torch
from torch.nn import functional as F

from gnn_extensions.asep_models import AsepModel, ResidueCapacity, VARIANTS, shuffled_edges


@pytest.fixture
def graph_pair():
    generator = torch.Generator().manual_seed(43)
    nb, ng = 7, 11
    return {
        "id": "fixture",
        "x_b": torch.randn(nb, 512, generator=generator),
        "x_g": torch.randn(ng, 480, generator=generator),
        "onehot_b": F.one_hot(torch.arange(nb) % 20, 20).float(),
        "onehot_g": F.one_hot(torch.arange(ng) % 20, 20).float(),
        "edge_index_b": torch.stack([torch.arange(nb), (torch.arange(nb) + 1) % nb]),
        "edge_index_g": torch.stack([torch.arange(ng), (torch.arange(ng) + 1) % ng]),
        "labels": {
            "y_b": torch.zeros(nb), "y_g": torch.zeros(ng),
            "edge_index_bg": torch.tensor([[0, 2], [3, 5]]),
        },
    }


@pytest.mark.parametrize("variant", VARIANTS)
def test_inference_excludes_all_supervision(graph_pair, variant):
    torch.manual_seed(13)
    model = AsepModel(variant, dim=16).eval()
    output = model(graph_pair)
    changed = copy.deepcopy(graph_pair)
    # Removing every label is stronger than checking only a particular label value.
    del changed["labels"]
    actual = model(changed)
    assert output["node"].shape == (11,)
    assert output["contact"].shape == (7, 11)
    assert all(torch.equal(output[key], actual[key]) for key in output)
    changed["x_b"] = torch.randn_like(changed["x_b"]) * 3
    assert not torch.allclose(output["node"], model(changed)["node"], atol=1e-6)


@pytest.mark.parametrize("variant", [v for v in VARIANTS if v != "shuffled_graph"])
def test_independent_partner_permutations(graph_pair, variant):
    torch.manual_seed(5)
    model = AsepModel(variant, dim=16).eval()
    output = model(graph_pair)
    changed = copy.deepcopy(graph_pair)
    permutations = {}
    for partner in ("b", "g"):
        permutation = torch.randperm(len(graph_pair[f"x_{partner}"]))
        inverse = torch.argsort(permutation)
        permutations[partner] = permutation
        changed[f"x_{partner}"] = graph_pair[f"x_{partner}"][permutation]
        changed[f"onehot_{partner}"] = graph_pair[f"onehot_{partner}"][permutation]
        changed[f"edge_index_{partner}"] = inverse[graph_pair[f"edge_index_{partner}"]]
    actual = model(changed)
    assert torch.allclose(output["node"][permutations["g"]], actual["node"], atol=2e-6)
    expected = output["contact"][permutations["b"]][:, permutations["g"]]
    assert torch.allclose(expected, actual["contact"], atol=2e-6)


def test_contact_supervision_is_the_only_change(graph_pair):
    torch.manual_seed(27)
    node = AsepModel("node_graph", dim=16).eval()
    torch.manual_seed(27)
    contact = AsepModel("contact_graph", dim=16).eval()
    node_output, contact_output = node(graph_pair), contact(graph_pair)
    assert node.state_dict().keys() == contact.state_dict().keys()
    assert all(torch.equal(node_output[key], contact_output[key]) for key in node_output)
    y_g = graph_pair["labels"]["y_g"]
    y_contact = torch.zeros_like(contact_output["contact"])
    edge_index = graph_pair["labels"]["edge_index_bg"]
    y_contact[edge_index[0], edge_index[1]] = 1
    loss = F.binary_cross_entropy_with_logits(contact_output["node"], y_g)
    loss = loss + F.binary_cross_entropy_with_logits(contact_output["contact"], y_contact)
    loss.backward()
    assert contact.contact_g.weight.grad.abs().sum() > 0
    assert contact.graph_g.convs[0].lin_l.weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in contact.parameters())


def test_shuffled_graph_is_reproducible_and_retains_structure():
    edge_index = torch.tensor([[0, 0, 1, 2, 3, 4], [1, 3, 2, 4, 4, 0]])
    actual = shuffled_edges(edge_index, 5, seed=9, sample_id="example")
    assert torch.equal(actual, shuffled_edges(edge_index, 5, seed=9, sample_id="example"))
    assert actual.shape == edge_index.shape
    assert sorted(torch.bincount(actual[0], minlength=5).tolist()) == [1, 1, 1, 1, 2]
    assert sorted(torch.bincount(actual[1], minlength=5).tolist()) == [1, 1, 1, 1, 2]
    assert torch.unique(actual, dim=1).shape[1] == torch.unique(edge_index, dim=1).shape[1]


def test_shuffled_control_changes_only_graph_association(graph_pair):
    torch.manual_seed(5)
    graph = AsepModel("node_graph", dim=16).eval()
    torch.manual_seed(5)
    shuffled = AsepModel("shuffled_graph", dim=16).eval()
    assert graph.state_dict().keys() == shuffled.state_dict().keys()
    assert all(torch.equal(graph.state_dict()[key], value)
               for key, value in shuffled.state_dict().items())
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in shuffled.parameters())
    output = shuffled(graph_pair)
    assert torch.equal(output["node"], shuffled(graph_pair)["node"])
    assert not torch.allclose(output["node"], graph(graph_pair)["node"], atol=1e-6)
    expected_inputs = copy.deepcopy(graph_pair)
    for partner in ("b", "g"):
        expected_inputs[f"edge_index_{partner}"] = shuffled_edges(
            graph_pair[f"edge_index_{partner}"], len(graph_pair[f"x_{partner}"]),
            sample_id=f"{graph_pair['id']}:{partner}",
        )
    assert torch.equal(output["node"], graph(expected_inputs)["node"])


def test_paired_capacity_matches_graph_parameters_and_interleaved_structure():
    graph = AsepModel("paired_graph", dim=16)
    capacity = AsepModel("paired_capacity", dim=16)
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in capacity.parameters())
    assert len(graph.graph_b.convs) == len(capacity.capacity_b.layers) == 2
    assert len(graph.graph_g.convs) == len(capacity.capacity_g.layers) == 2
    for partner in ("b", "g"):
        assert len(getattr(graph, f"pair_{partner}")) == len(getattr(capacity, f"pair_{partner}")) == 2
        assert len(getattr(graph, f"pair_norm_{partner}")) == len(getattr(capacity, f"pair_norm_{partner}")) == 2
    assert capacity.graph_b is None and capacity.graph_g is None


def test_residue_capacity_step_preserves_existing_forward():
    torch.manual_seed(41)
    capacity = ResidueCapacity(16)
    x = torch.randn(7, 16)
    expected = x
    for layer, norm in zip(capacity.layers, capacity.norms):
        expected = norm(expected + layer(expected))
    assert torch.equal(capacity(x), expected)
    actual = capacity.step(capacity.step(x, 0), 1)
    assert torch.equal(actual, expected)


def test_paired_capacity_ignores_edges_and_keeps_partner_conditioning(graph_pair):
    torch.manual_seed(57)
    model = AsepModel("paired_capacity", dim=16).eval()
    expected = model(graph_pair)
    changed = copy.deepcopy(graph_pair)
    for partner in ("b", "g"):
        changed[f"edge_index_{partner}"] = torch.empty((2, 0), dtype=torch.long)
    actual = model(changed)
    assert all(torch.equal(expected[key], actual[key]) for key in expected)
    changed["x_b"] = torch.randn_like(changed["x_b"])*3
    assert not torch.allclose(expected["node"], model(changed)["node"], atol=1e-6)

