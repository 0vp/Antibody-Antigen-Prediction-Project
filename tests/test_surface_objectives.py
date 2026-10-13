"""Check objective integration and the boundary that keeps tests out of tuning."""
import json

import pytest
import torch

from gnn_extensions.rank_surface_experiment import training_sets
from gnn_extensions.surface_objectives import surface_loss


def test_ranking_changes_node_gradient_only_and_has_no_extra_parameters():
    labels = {"y_g": torch.tensor([1., 0., 1., 0.]), "coarse_y_g": torch.tensor([.2, .8])}
    output = {"node": torch.tensor([-.2, .5, .3, -.5], requires_grad=True),
              "coarse": torch.tensor([-.4, .1], requires_grad=True)}
    ordinary = torch.autograd.grad(surface_loss(output, labels), tuple(output.values()), retain_graph=True)
    ranking = torch.autograd.grad(surface_loss(output, labels, "rank"), tuple(output.values()))
    assert not torch.allclose(ordinary[0], ranking[0])
    torch.testing.assert_close(ordinary[1], ranking[1])
    assert torch.isfinite(ranking[0]).all()


def test_ranking_zero_weight_exactly_matches_bce():
    labels = {"y_g": torch.tensor([1., 0.]), "coarse_y_g": torch.tensor([.3])}
    output = {"node": torch.tensor([.2, .1]), "coarse": torch.tensor([.5])}
    torch.testing.assert_close(surface_loss(output, labels), surface_loss(output, labels, "rank", 0.))


def test_retired_test_and_overlap_cannot_enter_selection(tmp_path):
    bundle = {"samples": [{"id": name} for name in ("a", "b", "c")],
              "split": {"train": ["a"], "val": ["b"], "test": ["c"]}}
    path = tmp_path/"split.json"
    path.write_text(json.dumps({"split": {"train": ["a", "c"], "val": ["b"]}}))
    with pytest.raises(ValueError, match="Retired official test"):
        training_sets(bundle, path)
    path.write_text(json.dumps({"split": {"train": ["a"], "val": ["a"]}}))
    with pytest.raises(ValueError, match="IDs overlap"):
        training_sets(bundle, path)
