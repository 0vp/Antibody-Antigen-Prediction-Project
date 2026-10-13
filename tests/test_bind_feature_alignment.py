import pytest
import torch

from gnn_extensions.bind_feature_alignment import alignment_record


def test_alignment_hashes_preserve_selected_order():
    indices = torch.tensor([0, 2])
    onehot = torch.nn.functional.one_hot(torch.tensor([0, 2]), 20).float()
    record = alignment_record("ACD", indices, onehot, indices)
    assert set(record) == {"node_sequence_sha256", "seqpos_sha256", "nodes"}
    assert all(len(record[key]) == 64 for key in ("node_sequence_sha256", "seqpos_sha256"))
    assert record["nodes"] == 2
    changed = alignment_record("ACD", indices.flip(0), onehot.flip(0), indices.flip(0))
    assert all(record[key] != changed[key] for key in ("node_sequence_sha256", "seqpos_sha256"))


def test_alignment_rejects_same_shape_wrong_residue_order():
    indices = torch.tensor([0, 2])
    wrong = torch.nn.functional.one_hot(torch.tensor([2, 0]), 20).float()
    with pytest.raises(ValueError, match="identities/order"):
        alignment_record("ACD", indices, wrong, indices)
