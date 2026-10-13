import pytest
import torch

from gnn_extensions.antibody_numbering import is_abm_cdr, martin_full_sequence_mask


@pytest.mark.parametrize("chain,lower,upper", [("H", 26, 35), ("H", 50, 58), ("H", 95, 102), ("L", 24, 34), ("L", 50, 56), ("L", 89, 97)])
def test_exact_as_ep_abm_boundaries(chain, lower, upper):
    assert is_abm_cdr(lower, chain) and is_abm_cdr(upper, chain)
    assert not is_abm_cdr(lower-1, chain) and not is_abm_cdr(upper+1, chain)


def result():
    return {"scheme": "martin", "chain_type": "H", "query_start": 2, "query_end": 6, "error": None,
            "numbering": [((25, " "), "A"), ((26, " "), "C"), ((26, "A"), "D"), ((27, " "), "-"), ((35, " "), "E"), ((36, " "), "F")]}


def test_mask_preserves_full_sequence_offset_and_insertion_cdr_residues():
    mask = martin_full_sequence_mask("GGACDEFG", result(), "H")
    assert torch.equal(mask, torch.tensor([False, False, False, True, True, True, False, False]))


@pytest.mark.parametrize("change", [{"scheme": "imgt"}, {"chain_type": "K"}, {"error": "failed"}, {"query_end": 7}])
def test_inconsistent_numbering_is_rejected(change):
    value = result()
    value.update(change)
    with pytest.raises(ValueError):
        martin_full_sequence_mask("GGACDEFG", value, "H")


def test_numbered_amino_acids_must_match_original_full_sequence():
    with pytest.raises(ValueError):
        martin_full_sequence_mask("GGACDDFG", result(), "H")
