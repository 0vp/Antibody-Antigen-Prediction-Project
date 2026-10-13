"""Synthetic donor-map rules and antibody-only swap boundaries."""
import torch
from torch.nn import functional as F

from gnn_extensions.development_partner_swap import AB_FIELDS, donor_map, swapped_sample


def fixture(identifier, amino):
    return dict(id=identifier, onehot_b=F.one_hot(torch.tensor(amino), 20).float(),
                x_b=torch.randn(len(amino), 512), edge_index_b=torch.empty(2, 0, dtype=torch.long),
                node_pos_b=torch.randn(len(amino), 3), ab_surface={"sentinel": identifier},
                x_g=torch.randn(4, 480), labels={"y_g": torch.tensor([0., 1., 0., 1.])},
                mpnn_pretrained=torch.randn(4, 129))


def test_sorted_cyclic_donor_skips_identical_cdr_and_ignores_labels():
    samples = [fixture("c", [3, 4]), fixture("a", [0, 1]), fixture("b", [0, 1])]
    expected = {"a": "c", "b": "c", "c": "a"}
    assert donor_map(samples) == expected
    for sample in samples:
        sample["labels"] = object()
    assert donor_map(list(reversed(samples))) == expected


def test_swap_changes_only_declared_antibody_fields():
    original, donor = fixture("original", [0, 1]), fixture("donor", [2, 3, 4])
    changed = swapped_sample(original, donor)
    for key in original:
        assert changed[key] is (donor[key] if key in AB_FIELDS else original[key])
    assert changed["id"] == "original"
    assert changed["labels"] is original["labels"] and changed["mpnn_pretrained"] is original["mpnn_pretrained"]
