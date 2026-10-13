import pytest
import torch

from gnn_extensions.confirmation_feature_cache import coordinate_records


def test_confirmation_input_projection_never_returns_labels_or_antibody():
    bundle = {"samples": [dict(id="dev", seqpos_g=torch.tensor([0]), node_pos_g=torch.zeros(1, 3), labels="do not inspect"),
                          dict(id="test", seqpos_g=torch.tensor([2]), node_pos_g=torch.ones(1, 3),
                               labels=object(), node_pos_b="do not inspect")]}
    rows = coordinate_records(bundle, {"split": {"dev": ["dev"], "test": ["test"]}})
    assert set(rows) == {"test"}
    assert set(rows["test"]) == {"id", "seqpos_g", "node_pos_g"}
    assert rows["test"]["seqpos_g"].tolist() == [2]


@pytest.mark.parametrize("split", [{"dev": ["dev"], "test": ["dev"]},
                                   {"dev": [], "test": ["missing"]}])
def test_confirmation_input_projection_rejects_changed_cohort(split):
    with pytest.raises(ValueError):
        coordinate_records({"samples": [dict(id="dev")]}, {"split": split})
