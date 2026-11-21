"""Invariance and equivariance properties of the encoders.

The atomic encoder is the component that survives pretraining, so its symmetry
guarantees are the ones that must hold exactly rather than approximately.
"""

import dataclasses

import numpy as np
import pytest
import torch
from conftest import TEST_CONFIG, TEST_SURFACE, build_batch, build_graph, build_sample

from pretrain.data.collate import collate, segment_mean, to_padded
from pretrain.encoders.atomic import AtomicEncoder
from pretrain.encoders.geometry import (
    GaussianBasis,
    pairwise_distances,
    point_pair_features,
    sinusoidal_positions,
)
from pretrain.encoders.surface import SurfaceEncoder


def random_rotation(seed: int) -> np.ndarray:
    """A uniformly random proper rotation, via the QR decomposition."""
    rng = np.random.default_rng(seed)
    rotation, upper = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation = rotation * np.sign(np.diag(upper))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1.0
    return rotation


# --------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------


def test_gaussian_basis_peaks_at_its_centres():
    """A distance sitting on a centre must give that basis exactly one."""
    basis = GaussianBasis(bins=5, cutoff=4.0)
    centers = basis.centers
    values = basis(centers)
    np.testing.assert_allclose(torch.diagonal(values).detach().numpy(), 1.0, atol=1e-6)
    assert values.shape == (5, 5)
    assert float(values.max()) <= 1.0 + 1e-6


def test_gaussian_basis_rejects_bad_configuration():
    """Degenerate bin counts and cutoffs raise instead of producing empty features."""
    with pytest.raises(ValueError, match="bins"):
        GaussianBasis(bins=0, cutoff=1.0)
    with pytest.raises(ValueError, match="cutoff"):
        GaussianBasis(bins=4, cutoff=0.0)


def test_point_pair_features_are_invariant_to_rigid_motion():
    """Rotating and translating both oriented points leaves all four values fixed."""
    rng = np.random.default_rng(3)
    source = torch.tensor(rng.normal(size=(20, 3)), dtype=torch.float64)
    target = torch.tensor(rng.normal(size=(20, 3)), dtype=torch.float64)
    normals_s = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(20, 3))), dim=1)
    normals_t = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(20, 3))), dim=1)
    before = point_pair_features(source, normals_s, target, normals_t)

    rotation = torch.tensor(random_rotation(4), dtype=torch.float64)
    shift = torch.tensor([3.0, -7.0, 0.5], dtype=torch.float64)
    after = point_pair_features(
        source @ rotation.T + shift,
        normals_s @ rotation.T,
        target @ rotation.T + shift,
        normals_t @ rotation.T,
    )
    torch.testing.assert_close(before, after, atol=1e-12, rtol=1e-12)


def test_point_pair_features_known_configuration():
    """Two points one apart with aligned normals give an exactly predictable vector."""
    source = torch.tensor([[0.0, 0.0, 0.0]])
    target = torch.tensor([[1.0, 0.0, 0.0]])
    normal = torch.tensor([[1.0, 0.0, 0.0]])
    features = point_pair_features(source, normal, target, normal)
    # distance 1, both normals along the connecting direction, normals identical.
    np.testing.assert_allclose(features.numpy(), [[1.0, 1.0, 1.0, 1.0]], atol=1e-7)


def test_point_pair_features_handle_coincident_points():
    """A zero separation must give a zero direction, not a division by zero."""
    point = torch.zeros((1, 3))
    normal = torch.tensor([[0.0, 0.0, 1.0]])
    features = point_pair_features(point, normal, point.clone(), normal)
    assert torch.isfinite(features).all()
    assert float(features[0, 0]) == 0.0


def test_pairwise_distances_match_numpy():
    """Edge distances must equal a direct computation from coordinates."""
    rng = np.random.default_rng(5)
    positions = torch.tensor(rng.normal(size=(12, 3)), dtype=torch.float32)
    edges = torch.tensor([[0, 3, 7], [5, 1, 11]])
    got = pairwise_distances(positions, edges)
    want = np.linalg.norm(positions.numpy()[[0, 3, 7]] - positions.numpy()[[5, 1, 11]], axis=1)
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-6)


def test_sinusoidal_positions_are_bounded_and_distinct():
    """Encodings stay in [-1, 1] and differ between positions."""
    encoding = sinusoidal_positions(16, 8, torch.device("cpu"))
    assert encoding.shape == (16, 8)
    assert float(encoding.abs().max()) <= 1.0
    assert not torch.allclose(encoding[0], encoding[1])
    with pytest.raises(ValueError, match="even"):
        sinusoidal_positions(4, 7, torch.device("cpu"))


# --------------------------------------------------------------------------------------
# batch utilities
# --------------------------------------------------------------------------------------


def test_segment_mean_averages_and_reports_empty_segments():
    """Empty segments yield a zero row and a zero count, never a divide by zero."""
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 10.0]])
    index = torch.tensor([0, 0, 2])
    means, counts = segment_mean(values, index, segments=3)
    np.testing.assert_allclose(means.numpy(), [[2.0, 3.0], [0.0, 0.0], [10.0, 10.0]])
    np.testing.assert_allclose(counts.numpy(), [2.0, 0.0, 1.0])


def test_padding_round_trips_exactly():
    """Flat rows survive a trip through the padded form unchanged."""
    values = torch.arange(10.0).reshape(5, 2)
    batch_index = torch.tensor([0, 0, 0, 1, 1])
    padded, mask = to_padded(values, batch_index, n_chains=2)
    assert padded.shape == (2, 3, 2)
    assert mask.tolist() == [[True, True, True], [True, True, False]]
    from pretrain.data.collate import from_padded

    torch.testing.assert_close(from_padded(padded, mask), values)


# --------------------------------------------------------------------------------------
# the atomic encoder: the component we keep
# --------------------------------------------------------------------------------------


def test_atomic_encoder_is_invariant_to_rotation_and_translation():
    """The specification's invariance oracle, on both atom and residue outputs.

    A rigid motion of the coordinates must leave every embedding unchanged, because the
    only geometry the encoder reads is interatomic distance.
    """
    torch.manual_seed(0)
    graph = build_graph(80, 12, seed=7)
    rotation = random_rotation(11)
    moved = dataclasses.replace(
        graph,
        positions=(graph.positions @ rotation.T + np.array([12.0, -5.0, 2.0])).astype(np.float32),
        edge_distance=graph.edge_distance,
    )
    original = collate([build_sample(graph=graph, seed=7)])
    transformed = collate([build_sample(graph=moved, seed=7)])

    encoder = AtomicEncoder(TEST_CONFIG).eval()
    with torch.no_grad():
        before = encoder(original)
        after = encoder(transformed)
    torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-4)

    residues_before = AtomicEncoder.pool_residues(before, original)
    residues_after = AtomicEncoder.pool_residues(after, transformed)
    torch.testing.assert_close(residues_before, residues_after, atol=1e-5, rtol=1e-4)


def test_atomic_encoder_is_equivariant_to_atom_permutation():
    """Permuting the atom order permutes the outputs identically."""
    torch.manual_seed(0)
    batch = collate([build_sample(seed=2)])
    encoder = AtomicEncoder(TEST_CONFIG).eval()
    with torch.no_grad():
        reference = encoder(batch)

    rng = np.random.default_rng(13)
    order = rng.permutation(batch.total_atoms)
    inverse = np.argsort(order)
    permuted = dataclasses.replace(
        batch,
        positions=batch.positions[order],
        atomic_numbers=batch.atomic_numbers[order],
        formal_charge=batch.formal_charge[order],
        aromatic=batch.aromatic[order],
        atom_to_residue=batch.atom_to_residue[order],
        atom_batch=batch.atom_batch[order],
        edge_index=torch.as_tensor(inverse)[batch.edge_index],
        point_to_atom=torch.as_tensor(inverse)[batch.point_to_atom],
        region_atom=torch.as_tensor(inverse)[batch.region_atom],
    )
    permuted.validate()
    with torch.no_grad():
        shuffled = encoder(permuted)
    torch.testing.assert_close(shuffled, reference[order], atol=1e-5, rtol=1e-4)


def test_atomic_encoder_rejects_an_unsupported_element():
    """An element with no embedding row raises instead of being folded into one."""
    torch.manual_seed(0)
    batch = collate([build_sample(seed=3)])
    broken = dataclasses.replace(batch, atomic_numbers=torch.full_like(batch.atomic_numbers, 79))
    with pytest.raises(ValueError, match="supported"):
        AtomicEncoder(TEST_CONFIG)(broken)


def test_residue_pooling_averages_the_right_atoms():
    """Pooling must reproduce an explicit per-residue mean."""
    torch.manual_seed(0)
    batch = collate([build_sample(seed=4)])
    features = torch.randn(batch.total_atoms, 5)
    pooled = segment_mean(features, batch.atom_to_residue, batch.total_residues)[0]
    for residue in (0, batch.total_residues // 2, batch.total_residues - 1):
        rows = features[batch.atom_to_residue == residue]
        torch.testing.assert_close(pooled[residue], rows.mean(dim=0))


def test_region_pooling_flags_patches_without_atoms():
    """A patch whose region is empty is reported through the mask, not invented."""
    torch.manual_seed(0)
    batch = collate([build_sample(seed=5)])
    features = torch.randn(batch.total_atoms, TEST_CONFIG.feature_dim)
    pooled, valid = AtomicEncoder.pool_regions(features, batch)
    assert pooled.shape == (batch.total_patches, TEST_CONFIG.feature_dim)
    assert valid.shape == (batch.total_patches,)
    expected = torch.bincount(batch.region_patch, minlength=batch.total_patches) > 0
    torch.testing.assert_close(valid, expected)


# --------------------------------------------------------------------------------------
# the surface encoder: the scaffold
# --------------------------------------------------------------------------------------


def test_surface_encoder_returns_one_row_per_patch():
    """Output rows must line up with the flat patch table the objectives index."""
    torch.manual_seed(0)
    batch = collate([build_sample(seed=6), build_sample(seed=7)])
    encoder = SurfaceEncoder(TEST_CONFIG, chemistry_channels=2).eval()
    with torch.no_grad():
        features = encoder(batch)
    assert features.shape == (batch.total_patches, TEST_CONFIG.feature_dim)
    assert torch.isfinite(features).all()


def test_surface_encoder_keeps_chains_apart():
    """A chain's patch embeddings must not change when another chain joins the batch.

    Attention is masked per chain, so batching must not leak information between
    proteins. Point convolution and patch pooling are already per-chain by construction.
    """
    torch.manual_seed(0)
    encoder = SurfaceEncoder(TEST_CONFIG, chemistry_channels=2).eval()
    alone = collate([build_sample(seed=8)])
    together = collate([build_sample(seed=8), build_sample(seed=9)])
    with torch.no_grad():
        single = encoder(alone)
        paired = encoder(together)[: alone.total_patches]
    torch.testing.assert_close(single, paired, atol=1e-5, rtol=1e-4)


def test_surface_configuration_must_divide_into_heads():
    """A width that is not divisible by the head count is rejected at construction."""
    with pytest.raises(ValueError, match="divisible"):
        dataclasses.replace(TEST_CONFIG, feature_dim=33, surface_heads=2)


def test_chemistry_channel_mismatch_is_rejected():
    """A surface encoder built for a different channel count must fail loudly."""
    torch.manual_seed(0)
    batch = collate([build_sample(seed=10)])
    encoder = SurfaceEncoder(TEST_CONFIG, chemistry_channels=5)
    with pytest.raises(RuntimeError):
        encoder(batch)


def test_test_surface_configuration_is_self_consistent():
    """The shared test configuration must satisfy its own validation rules."""
    assert TEST_CONFIG.feature_dim % TEST_CONFIG.surface_heads == 0
    assert TEST_SURFACE.target_level == pytest.approx(1.4)


def test_visible_mask_stops_hidden_patches_reaching_visible_ones():
    """Objective B's context must not carry the content it asks the atoms to rebuild.

    Without the mask a visible patch token absorbs its hidden neighbours through the
    surface transformer, which is what let run ``full-11710024`` solve reconstruction
    while ignoring the atomic encoder entirely.
    """
    torch.manual_seed(0)
    batch = build_batch(3)
    encoder = SurfaceEncoder(TEST_CONFIG, batch.chemistry.shape[1]).eval()
    pooled = encoder.pool_patches(encoder.encode_points(batch), batch)
    patches, width = pooled.shape
    hidden = torch.rand(patches, generator=torch.Generator().manual_seed(3)) < 0.5
    # A random perturbation, not a constant one: LayerNorm would absorb a shift that
    # moves every channel of a patch equally, and the test would pass vacuously.
    noise = torch.randn(patches, width, generator=torch.Generator().manual_seed(11)) * 5.0

    def visible_drift(visible):
        with torch.no_grad():
            before = encoder.contextualize(pooled, batch, visible=visible)
            moved = pooled.clone()
            moved[hidden] += noise[hidden]
            after = encoder.contextualize(moved, batch, visible=visible)
        return (before[~hidden] - after[~hidden]).abs().max().item()

    assert visible_drift(None) > 1.0e-3, "unmasked contextualisation should leak"
    assert visible_drift(~hidden) == 0.0, "masked contextualisation must not leak"


def test_visible_mask_keeps_every_row_finite():
    """A hidden patch, and a chain that hides all of them, must not produce NaN."""
    torch.manual_seed(0)
    batch = build_batch(2)
    encoder = SurfaceEncoder(TEST_CONFIG, batch.chemistry.shape[1]).eval()
    pooled = encoder.pool_patches(encoder.encode_points(batch), batch)
    patches = pooled.shape[0]
    with torch.no_grad():
        half = torch.rand(patches, generator=torch.Generator().manual_seed(5)) < 0.5
        assert torch.isfinite(encoder.contextualize(pooled, batch, visible=half)).all()
        none_visible = torch.zeros(patches, dtype=torch.bool)
        assert torch.isfinite(encoder.contextualize(pooled, batch, visible=none_visible)).all()


def test_visible_mask_changes_the_result():
    """The mask must actually alter the encoding, or the experiment tests nothing."""
    torch.manual_seed(0)
    batch = build_batch(2)
    encoder = SurfaceEncoder(TEST_CONFIG, batch.chemistry.shape[1]).eval()
    pooled = encoder.pool_patches(encoder.encode_points(batch), batch)
    hidden = torch.rand(pooled.shape[0], generator=torch.Generator().manual_seed(7)) < 0.5
    with torch.no_grad():
        full = encoder.contextualize(pooled, batch)
        restricted = encoder.contextualize(pooled, batch, visible=~hidden)
    assert (full[~hidden] - restricted[~hidden]).abs().max() > 1.0e-3
