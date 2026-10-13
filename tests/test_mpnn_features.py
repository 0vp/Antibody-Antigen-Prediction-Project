from pathlib import Path

import pytest
import torch

from gnn_extensions.mpnn_features import encode_backbone, extract_pair, load_encoders


@pytest.fixture(scope="module")
def encoders():
    root = Path(__file__).resolve().parents[1]/"tmp/reference-proteinmpnn"
    weights = root/"vanilla_model_weights/v_48_020.pt"
    if not weights.exists():
        pytest.skip("Reference ProteinMPNN weights unavailable")
    torch.set_num_threads(1)
    return load_encoders(root, weights)


def test_structure_embeddings_are_pose_invariant_and_mask_missing(encoders):
    module, models = encoders
    generator = torch.Generator().manual_seed(55)
    ca = torch.randn(18, 3, generator=generator).cumsum(0)*3.
    backbone = ca[:, None]+torch.randn(18, 4, 3, generator=generator)
    backbone[6] = float("nan")
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1
    for model in models.values():
        original = encode_backbone(module, model, backbone)
        transformed = encode_backbone(module, model, backbone@q+17.)
        assert original.shape == (18, 129)
        assert original[6].eq(0).all()
        torch.testing.assert_close(original, transformed, atol=2e-4, rtol=2e-4)
        assert not original.requires_grad


def test_node_selection_requires_existing_coordinate_alignment(encoders):
    module, models = encoders
    backbone = torch.randn(12, 4, 3, generator=torch.Generator().manual_seed(99))
    selected = torch.tensor([0, 3, 7, 11])
    features, row = extract_pair(module, models, backbone, selected, backbone[selected, 1]+5.)
    assert row["selected_nodes"] == 4
    assert features["pretrained"].shape == (4, 129)
    assert not torch.equal(features["pretrained"], features["random"])
    with pytest.raises(ValueError, match="ordering disagree"):
        extract_pair(module, models, backbone, selected, backbone[selected.flip(0), 1])
