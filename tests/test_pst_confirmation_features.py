"""The confirmation feature adapter exposes only sequence/order inputs."""
import pytest
import torch

from gnn_extensions.pst_confirmation_features import identity_records


def test_identity_records_whitelist_and_retains_confirmation_order():
    split = {"split": {"dev": ["dev"], "test": ["second", "first"]}}
    rows = [dict(id=i, onehot_g=torch.eye(20)[:2], seqpos_g=torch.tensor([2, 8]),
                 labels=object(), x_b=object(), node_pos_b=object()) for i in ["dev", "first", "second"]]
    result = identity_records({"samples": rows}, split)
    assert list(result) == ["second", "first"]
    assert all(set(row) == {"onehot_g", "seqpos_g"} for row in result.values())


def test_identity_records_rejects_cohort_overlap_or_missing_id():
    row = dict(id="x", onehot_g=torch.eye(20)[:1], seqpos_g=torch.tensor([0]))
    with pytest.raises(ValueError, match="Malformed"):
        identity_records({"samples": [row]}, {"split": {"dev": ["x"], "test": ["x"]}})
    with pytest.raises(ValueError, match="identities"):
        identity_records({"samples": [row]}, {"split": {"dev": [], "test": ["x", "missing"]}})
