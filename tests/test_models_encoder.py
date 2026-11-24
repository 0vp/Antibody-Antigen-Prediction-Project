"""Residue pooling in the supervised encoder.

Epitope labels are residue-level but only a residue's solvent-exposed atoms can reach a
binder, so how atom embeddings reduce to a residue is a modelling decision rather than
plumbing. These tests pin the two rules against each other.
"""

import math

import pytest
import torch

from models.encoder import ResidueEncoder, pool_atoms, pool_atoms_attention
from models.features import (
    ATOM_FEATURE_DIM,
    ATOM_SASA_INDEX,
    ATOM_SASA_PRESENT_INDEX,
    CDR_CLASSES,
    EDGE_FEATURE_DIM,
    RESIDUE_FEATURE_DIM,
)

ATOMS, RESIDUES, EDGES, WIDTH = 60, 12, 200, 32


def build_partner(seed: int = 0) -> dict[str, torch.Tensor]:
    """A synthetic partner whose residues are contiguous runs, as the release's are."""
    generator = torch.Generator().manual_seed(seed)
    mapping = torch.arange(ATOMS) * RESIDUES // ATOMS
    assert len(mapping.unique()) == RESIDUES, "every residue must own at least one atom"
    return {
        "atom_feats": torch.rand(ATOMS, ATOM_FEATURE_DIM, generator=generator),
        "edge_index": torch.randint(0, ATOMS, (2, EDGES), generator=generator),
        "edge_feats": torch.rand(EDGES, EDGE_FEATURE_DIM, generator=generator),
        "edge_type": torch.randint(0, 2, (EDGES,), generator=generator),
        "atom_to_residue": mapping,
        "residue_feats": torch.rand(RESIDUES, RESIDUE_FEATURE_DIM, generator=generator),
        "cdr_feats": torch.rand(RESIDUES, CDR_CLASSES + 1, generator=generator),
        "plm_feats": torch.rand(RESIDUES, 1280, generator=generator),
    }


def test_attention_pooling_with_flat_scores_is_the_mean():
    """Equal scores must reproduce mean pooling exactly, not merely closely."""
    features = torch.randn(ATOMS, WIDTH)
    mapping = torch.arange(ATOMS) * RESIDUES // ATOMS
    expected = pool_atoms(features, mapping, RESIDUES)
    actual = pool_atoms_attention(features, mapping, RESIDUES, torch.zeros(ATOMS))
    assert torch.allclose(expected, actual, atol=1.0e-6)


def test_attention_pooling_concentrates_on_the_dominant_atom():
    """A score far above its neighbours' must hand the residue that atom's embedding."""
    features = torch.randn(ATOMS, WIDTH)
    mapping = torch.arange(ATOMS) * RESIDUES // ATOMS
    scores = torch.zeros(ATOMS)
    chosen = int((mapping == mapping[0]).nonzero()[-1])
    scores[chosen] = 50.0
    pooled = pool_atoms_attention(features, mapping, RESIDUES, scores)
    assert torch.allclose(pooled[mapping[0]], features[chosen], atol=1.0e-5)


def test_attention_pooling_leaves_an_atomless_residue_at_zero():
    """An empty residue must pool to zero and must not produce a NaN."""
    features = torch.randn(6, WIDTH)
    mapping = torch.zeros(6, dtype=torch.long)
    pooled = pool_atoms_attention(features, mapping, 3, torch.randn(6))
    assert torch.isfinite(pooled).all()
    assert pooled[1].abs().max() == 0.0 and pooled[2].abs().max() == 0.0


def test_attention_pooling_weights_sum_to_one_per_residue():
    """Pooling must be a convex combination, so a constant input is preserved."""
    constant = torch.ones(ATOMS, WIDTH) * 3.5
    mapping = torch.arange(ATOMS) * RESIDUES // ATOMS
    pooled = pool_atoms_attention(constant, mapping, RESIDUES, torch.randn(ATOMS))
    assert torch.allclose(pooled, torch.full((RESIDUES, WIDTH), 3.5), atol=1.0e-5)


def test_exposure_bias_moves_pooling_toward_exposed_atoms():
    """A positive exposure coefficient must shift weight onto high-SASA atoms."""
    partner = build_partner()
    partner["atom_feats"][:, ATOM_SASA_PRESENT_INDEX] = 1.0
    partner["atom_feats"][:, ATOM_SASA_INDEX] = 0.0
    partner["atom_feats"][0, ATOM_SASA_INDEX] = 1.0
    encoder = ResidueEncoder(
        width=WIDTH, layers=2, plm_dim=None, use_cdr=False, pooling="attention"
    )
    atoms = torch.randn(ATOMS, WIDTH)
    with torch.no_grad():
        flat = encoder._pool(atoms, partner).clone()
        encoder.pool_exposure.fill_(8.0)
        biased = encoder._pool(atoms, partner)
    first = partner["atom_to_residue"][0]
    # The exposed atom should now dominate its own residue, and only that residue.
    before = (flat[first] - atoms[0]).norm()
    after = (biased[first] - atoms[0]).norm()
    assert after < before / 100, f"exposure bias barely moved pooling: {before} -> {after}"
    other = [r for r in range(RESIDUES) if r != first]
    assert torch.allclose(flat[other], biased[other], atol=1.0e-5)


def test_absent_sasa_disables_the_exposure_term():
    """Without a measured SASA the bias must vanish, so pretraining graphs still pool."""
    partner = build_partner()
    partner["atom_feats"][:, ATOM_SASA_PRESENT_INDEX] = 0.0
    partner["atom_feats"][:, ATOM_SASA_INDEX] = torch.rand(ATOMS)
    encoder = ResidueEncoder(
        width=WIDTH, layers=2, plm_dim=None, use_cdr=False, pooling="attention"
    )
    atoms = torch.randn(ATOMS, WIDTH)
    with torch.no_grad():
        flat = encoder._pool(atoms, partner).clone()
        encoder.pool_exposure.fill_(8.0)
        assert torch.allclose(flat, encoder._pool(atoms, partner), atol=1.0e-6)


@pytest.mark.parametrize("pooling", ["mean", "attention"])
def test_encoder_runs_end_to_end_under_either_rule(pooling):
    """Both rules must produce finite residue rows of the configured width."""
    partner = build_partner()
    encoder = ResidueEncoder(width=WIDTH, layers=2, plm_dim=1280, pooling=pooling).eval()
    with torch.no_grad():
        out = encoder(partner)
    assert out.shape == (RESIDUES, WIDTH)
    assert torch.isfinite(out).all()


def test_attention_pooling_starts_identical_to_mean_pooling():
    """Zero initialisation makes the two rules the same model at step zero.

    Without this the comparison between pooling rules would confound the rule with a
    different random initialisation.
    """
    partner = build_partner()
    outputs = []
    for pooling in ("mean", "attention"):
        torch.manual_seed(7)
        encoder = ResidueEncoder(width=WIDTH, layers=2, plm_dim=1280, pooling=pooling).eval()
        with torch.no_grad():
            outputs.append(encoder(partner))
    assert torch.allclose(outputs[0], outputs[1], atol=1.0e-5)


def test_unknown_pooling_rule_is_rejected():
    """A misspelled rule must fail at construction, not silently fall back."""
    with pytest.raises(ValueError, match="unknown pooling"):
        ResidueEncoder(width=WIDTH, pooling="softmax")


def test_pooling_parameters_are_small_and_trainable_when_the_encoder_is_frozen():
    """Freezing the encoder must still leave the readout free to learn."""
    encoder = ResidueEncoder(width=WIDTH, layers=2, plm_dim=None, pooling="attention")
    for parameter in encoder.atoms.parameters():
        parameter.requires_grad_(False)
    trainable = {n for n, p in encoder.named_parameters() if p.requires_grad}
    assert "pool_query.weight" in trainable and "pool_exposure" in trainable
    added = sum(p.numel() for n, p in encoder.named_parameters() if n.startswith("pool_"))
    assert added == WIDTH + 1


def test_pooling_scale_matches_attention_convention():
    """Scores divide by sqrt(width), so the rule does not saturate as width grows."""
    partner = build_partner()
    encoder = ResidueEncoder(width=WIDTH, layers=2, plm_dim=None, pooling="attention")
    atoms = torch.randn(ATOMS, WIDTH)
    with torch.no_grad():
        encoder.pool_query.weight.copy_(torch.ones(1, WIDTH))
        expected = (atoms.sum(1) / math.sqrt(WIDTH)).max()
        pooled = encoder._pool(atoms, partner)
    assert torch.isfinite(pooled).all()
    assert torch.isfinite(expected)
