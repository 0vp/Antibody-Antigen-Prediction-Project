"""Full-sequence alignment, feature isolation and unchanged surface architecture."""
import copy
import sys

import esm
import pytest
import torch

from gnn_extensions.asep_surface_models import SurfSurfaceModel
from gnn_extensions.pst_features import (ARMS, build_antigen_graph, extract_record,
                                         install_native_scatter_compat, replace_antigen_features)
from gnn_extensions.pst_surface_experiment import state_digest
from test_asep_surface_models import encoder_class, surface_pair


def record():
    backbone = torch.zeros(5, 4, 3)
    backbone[:, 1] = torch.tensor([[0., 0., 0.], [float("nan"), 0., 0.], [4., 0., 0.],
                                   [20., 0., 0.], [24., 0., 0.]])
    return {"sequence_g": "ACDEF", "backbone_g": backbone, "node_seqindex_g": torch.tensor([4, 0, 2])}


def alphabet():
    return esm.data.Alphabet.from_architecture("ESM-1b")


def test_full_sequence_missing_ca_isolated_and_bos_eos_offset():
    sample = record()
    data = build_antigen_graph(sample, alphabet(), "graph")
    assert len(data.x) == 7
    assert data.x[0] == alphabet().cls_idx and data.x[-1] == alphabet().eos_idx
    expected = {(1, 3), (3, 1), (4, 5), (5, 4)}
    assert set(map(tuple, data.edge_index.T.tolist())) == expected
    assert 2 not in data.edge_index  # Missing SEQRES residue preserves token position.
    assert 0 not in data.edge_index and 6 not in data.edge_index


def test_graph_rigid_invariant_and_label_partner_independent():
    sample = record()
    expected = build_antigen_graph(sample, alphabet(), "graph")
    changed = copy.deepcopy(sample)
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    changed["backbone_g"] = changed["backbone_g"]@rotation.T + 9
    changed["labels"] = changed["backbone_b"] = object()
    actual = build_antigen_graph(changed, alphabet(), "graph")
    assert torch.equal(expected.edge_index, actual.edge_index)
    assert torch.equal(expected.x, actual.x)


def test_none_and_empty_are_distinct_and_sequence_identical():
    data = [build_antigen_graph(record(), alphabet(), arm) for arm in ARMS]
    assert data[0].edge_index is None
    assert data[1].edge_index.shape == (2, 0)
    assert all(torch.equal(data[0].x, item.x) for item in data[1:])
    broken = record()
    broken["sequence_g"] = "A"
    with pytest.raises(ValueError, match="align"):
        build_antigen_graph(broken, alphabet(), "graph")


def test_curated_output_order_preserved_and_labels_unread():
    class FakeFrozenModel:
        alphabet = alphabet()

        def __call__(self, data, return_repr):
            assert return_repr
            return torch.arange(len(data.x), dtype=torch.float32)[:, None].expand(-1, 480)

    sample = record()
    sample["labels"] = sample["backbone_b"] = object()
    result = extract_record(FakeFrozenModel(), sample)
    for arm in ARMS:
        assert result[arm].shape == (3, 480)
        assert torch.equal(result[arm][:, 0], torch.tensor([5., 1., 3.]))
        assert result[arm].dtype == torch.float32
    sample["node_seqindex_g"] = torch.tensor([1])
    with pytest.raises(ValueError, match="observed"):
        extract_record(FakeFrozenModel(), sample)


def test_replacement_only_changes_xg_and_rejects_misalignment(surface_pair):
    sample = dict(surface_pair, id="fixture")
    prior = sample["x_g"].clone()
    replacement = torch.randn_like(sample["x_g"])
    changed = replace_antigen_features([sample], {"fixture": replacement})[0]
    assert changed is not sample and changed["x_g"] is replacement
    for key in sample:
        if key != "x_g":
            assert changed[key] is sample[key]
    assert torch.equal(sample["x_g"], prior)
    with pytest.raises(ValueError, match="align"):
        replace_antigen_features([sample], {"fixture": replacement[:-1]})


def test_replaced_features_reach_point_owner_and_fine_paths(encoder_class, surface_pair):
    sample = dict(surface_pair, id="fixture")
    replacement = torch.randn_like(sample["x_g"])
    changed = replace_antigen_features([sample], {"fixture": replacement})[0]
    model = SurfSurfaceModel(encoder_class, "baseline", dim=16).eval()
    captured = {}
    model.point_g[0].register_forward_pre_hook(lambda _, args: captured.update(point=args[0]))
    model.residue_g[0].register_forward_pre_hook(lambda _, args: captured.update(residue=args[0]))
    model(changed)
    torch.testing.assert_close(captured["point"][:, 25:], replacement[changed["ag_surface"]["owner"]])
    torch.testing.assert_close(captured["residue"], replacement)


def test_all_arms_have_exact_common_initialization_and_label_independent_forward(encoder_class, surface_pair):
    hashes, counts = [], []
    for arm in ARMS:
        torch.manual_seed(7)
        model = SurfSurfaceModel(encoder_class, "baseline", dim=16).eval()
        hashes.append(state_digest(model))
        counts.append(sum(p.numel() for p in model.parameters()))
    assert len(set(hashes)) == len(set(counts)) == 1
    expected = model(surface_pair)
    poisoned = dict(surface_pair, labels=object())
    actual = model(poisoned)
    torch.testing.assert_close(expected["node"], actual["node"])
    torch.testing.assert_close(expected["coarse"], actual["coarse"])


def test_native_scatter_mean_matches_group_reference_with_gradients(monkeypatch):
    previous = sys.modules.get("torch_scatter")
    # Record the previous module before the compatibility installer mutates it.
    monkeypatch.setitem(sys.modules, "torch_scatter", previous)
    calls = install_native_scatter_compat()
    source = torch.tensor([2., 4., 8., 10., 12.], requires_grad=True)
    index = torch.tensor([0, 0, 2, 2, 2])
    value = sys.modules["torch_scatter"].scatter_mean(source, index, dim=0, dim_size=4)
    torch.testing.assert_close(value, torch.tensor([3., 0., 10., 0.]))
    value.sum().backward()
    torch.testing.assert_close(source.grad, torch.tensor([.5, .5, 1/3, 1/3, 1/3]))
    assert calls == {"mean": 1}
