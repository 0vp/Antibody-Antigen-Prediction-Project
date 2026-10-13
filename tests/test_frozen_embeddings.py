import pytest
import torch

from gnn_extensions.frozen_embeddings import AsepFrozenEmbedder, select_full_sequence_nodes


class FakeEsm:
    def __call__(self, tokens, repr_layers, return_contacts):
        assert repr_layers == [12] and not return_contacts
        return {"representations": {12: tokens.float().unsqueeze(-1).expand(-1, -1, 480)}}


class FakeAntibody:
    def __init__(self):
        self.calls = []

    def embed(self, sequences, hidden_layer, return_attention):
        self.calls.append(list(sequences))
        assert hidden_layer == -1 and not return_attention
        return [torch.tensor([-100.] + [float(ord(aa)) for aa in s] + [-200.]).unsqueeze(-1).expand(-1, 512) for s in sequences]


@pytest.fixture
def extractor():
    result = object.__new__(AsepFrozenEmbedder)
    result.device = torch.device("cpu")
    result.esm = FakeEsm()
    result.batch_converter = lambda pairs: (None, None, torch.tensor([[999] + [ord(aa) for aa in pairs[0][1]] + [888]]))
    result.antiberty = FakeAntibody()
    result._cache = {}
    return result


def test_antigen_removes_both_special_tokens_and_keeps_full_context(extractor):
    full = extractor.antigen("ACDE")
    assert full.shape == (4, 480)
    assert full[:, 0].tolist() == [65., 67., 68., 69.]
    masked = select_full_sequence_nodes(full, torch.tensor([False, True, False, True]))
    assert masked[:, 0].tolist() == [67., 69.]


def test_antibody_chain_inputs_are_independent_and_output_order_is_heavy_light(extractor):
    full = extractor.antibody("ACD", "EF")
    assert extractor.antiberty.calls == [["ACD", "EF"]]
    assert full.shape == (5, 512)
    assert full[:, 0].tolist() == [65., 67., 68., 69., 70.]
    full.fill_(0)
    assert extractor.antibody("ACD", "EF")[0, 0] == 65
    assert len(extractor.antiberty.calls) == 1


def test_masked_features_masks_after_full_sequence_inference(extractor):
    out = extractor.masked_features("ACD", "EF", "GHIK", torch.tensor([False, True, False, True, False]), torch.tensor([True, False, False, True]))
    assert out["x_b"][:, 0].tolist() == [67., 69.]
    assert out["x_g"][:, 0].tolist() == [71., 75.]
    assert extractor.antiberty.calls == [["ACD", "EF"]]
    assert not out["x_b"].requires_grad


@pytest.mark.parametrize("mask", [torch.tensor([1, 0, 1]), torch.tensor([True]), torch.ones(3, 1, dtype=torch.bool)])
def test_masks_require_exact_full_sequence_boolean_alignment(mask):
    with pytest.raises(ValueError):
        select_full_sequence_nodes(torch.ones(3, 4), mask)


@pytest.mark.parametrize("sequence", ["", "ACX", "acd", "AC D"])
def test_sequences_do_not_silently_normalize_or_truncate(extractor, sequence):
    with pytest.raises(ValueError):
        extractor.antigen(sequence)


def test_antibody_overlength_rejected_before_backend(extractor):
    with pytest.raises(ValueError):
        extractor.antibody("A" * 511, "C" * 100)
    assert not extractor.antiberty.calls


def test_nonfinite_embedding_is_rejected():
    with pytest.raises(ValueError):
        select_full_sequence_nodes(torch.tensor([[float("nan")]]), torch.tensor([True]))


def test_extracted_features_support_training_of_downstream_weights(extractor):
    layer = torch.nn.Linear(480, 1)
    layer(extractor.antigen("ACD")).sum().backward()
    assert torch.isfinite(layer.weight.grad).all()
