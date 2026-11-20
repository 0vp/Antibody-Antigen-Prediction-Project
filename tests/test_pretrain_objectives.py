"""Known-answer checks of the three objectives.

Every expectation here is a closed form a reader can verify by hand: ``log M`` for an
uninformative InfoNCE, zero for a quantiser sitting on its codebook, an exact masked
fraction, and a Chamfer distance that vanishes only when two point sets coincide.
"""

import dataclasses
import math

import numpy as np
import pytest
import torch
from conftest import TEST_CONFIG, build_batch

from pretrain.config import PretrainConfig
from pretrain.objectives.contrastive import alignment_accuracy, info_nce
from pretrain.objectives.losses import LossRecord, total_loss
from pretrain.objectives.masking import mask_patches
from pretrain.objectives.reconstruct import chamfer_distance, patch_targets
from pretrain.objectives.vq import VectorQuantizer

# --------------------------------------------------------------------------------------
# objective A: contrastive
# --------------------------------------------------------------------------------------


def test_info_nce_of_uninformative_embeddings_is_log_m():
    """Identical embeddings make every logit equal, so the loss is exactly ``log M``."""
    for count in (4, 16, 64):
        features = torch.ones(count, 8)
        loss = info_nce(features, features.clone(), temperature=0.1)
        assert float(loss) == pytest.approx(math.log(count), abs=1e-5)


def test_info_nce_approaches_zero_for_a_dominant_diagonal():
    """Perfectly aligned, mutually orthogonal pairs drive the loss to zero."""
    count = 16
    features = torch.eye(count, count)
    loss = info_nce(features, features.clone(), temperature=0.01)
    assert float(loss) < 1e-5


def test_info_nce_is_symmetric_in_its_two_arguments():
    """Swapping the modalities must not change the value."""
    rng = np.random.default_rng(0)
    first = torch.tensor(rng.normal(size=(12, 6)), dtype=torch.float32)
    second = torch.tensor(rng.normal(size=(12, 6)), dtype=torch.float32)
    forward = info_nce(first, second, temperature=0.2)
    backward = info_nce(second, first, temperature=0.2)
    torch.testing.assert_close(forward, backward)


def test_info_nce_excludes_invalid_rows_entirely():
    """A masked-out row must not act as an anchor or as a negative."""
    features = torch.eye(4)
    valid = torch.tensor([True, True, True, False])
    restricted = info_nce(features, features.clone(), 0.1, valid)
    direct = info_nce(features[:3], features[:3].clone(), 0.1)
    torch.testing.assert_close(restricted, direct)


def test_info_nce_rejects_degenerate_input():
    """Fewer than two usable patches, or a non-positive temperature, must raise."""
    with pytest.raises(ValueError, match="at least two"):
        info_nce(torch.ones(1, 4), torch.ones(1, 4), 0.1)
    with pytest.raises(ValueError, match="temperature"):
        info_nce(torch.ones(4, 4), torch.ones(4, 4), 0.0)
    with pytest.raises(ValueError, match="same shape"):
        info_nce(torch.ones(4, 4), torch.ones(4, 5), 0.1)


def test_alignment_accuracy_reads_chance_then_perfection():
    """The diagnostic is 1/M when uninformative and 1.0 when perfectly aligned."""
    identical = torch.ones(8, 4)
    assert float(alignment_accuracy(identical, identical.clone())) == pytest.approx(1 / 8)
    separable = torch.eye(8)
    assert float(alignment_accuracy(separable, separable.clone())) == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# vector quantisation
# --------------------------------------------------------------------------------------


def identity_quantizer(seed: int = 0) -> VectorQuantizer:
    """A quantiser whose projection is the identity, so latents are controllable."""
    config = dataclasses.replace(TEST_CONFIG, feature_dim=8, code_dim=8, codebook_size=5)
    torch.manual_seed(seed)
    quantizer = VectorQuantizer(config)
    with torch.no_grad():
        quantizer.projection.weight.copy_(torch.eye(8))
        quantizer.projection.bias.zero_()
        quantizer.codebook.weight.copy_(torch.eye(5, 8) * 2.0)
    return quantizer


def test_latent_on_a_codebook_vector_has_zero_loss_and_that_code():
    """The specification's oracle: ``z = e_kappa`` gives loss 0 and index ``kappa``."""
    quantizer = identity_quantizer()
    codes = quantizer.codebook.weight.detach()
    result = quantizer(codes.clone())
    assert result.indices.tolist() == [0, 1, 2, 3, 4]
    assert float(result.loss.detach()) == pytest.approx(0.0, abs=1e-10)
    torch.testing.assert_close(result.quantized, codes)


def test_quantizer_assigns_the_nearest_codebook_vector():
    """Assignment must match an explicit nearest-neighbour search."""
    quantizer = identity_quantizer()
    rng = np.random.default_rng(1)
    latents = torch.tensor(rng.normal(scale=2.0, size=(30, 8)), dtype=torch.float32)
    codes = quantizer.codebook.weight.detach()
    expected = torch.cdist(latents, codes).argmin(dim=1)
    torch.testing.assert_close(quantizer.assign(latents), expected)


def test_straight_through_passes_the_gradient_unchanged():
    """``d quantized / d latents`` is the identity, which is the whole point."""
    quantizer = identity_quantizer()
    latents = torch.randn(6, 8, requires_grad=True)
    result = quantizer(latents)
    weights = torch.randn(6, 8)
    (result.quantized * weights).sum().backward()
    torch.testing.assert_close(latents.grad, weights, atol=1e-6, rtol=1e-5)


def test_quantizer_loss_gradient_is_the_commitment_term_in_closed_form():
    """``dL/dz`` must equal ``2 beta (z - e) / M`` exactly.

    The codebook term is written ``|| sg[z] - e ||^2``, so it contributes nothing to the
    latent's gradient; only the commitment term does. This is the value a reader can
    differentiate by hand, and it is checked to machine precision.

    Note on finite differences. The design specification asks for this gradient to be
    central-differenced, but that check is not well posed for any expression containing
    a stop-gradient: numerically ``sg[z]`` still carries the perturbation, so central
    differences measure ``2 beta (z - e)/M + 2 (z - e)/M`` and must disagree with
    autograd by construction. Verified directly, and recorded in
    ``docs/research/pretrain_deviations.md``. The differentiable parts are
    finite-differenced in the test below.
    """
    quantizer = identity_quantizer().double()
    torch.manual_seed(2)
    latents = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    quantizer(latents).loss.backward()

    codes = quantizer.codebook.weight.detach()[quantizer.assign(latents.detach())]
    expected = 2.0 * quantizer.config.commitment * (latents.detach() - codes) / latents.shape[0]
    torch.testing.assert_close(latents.grad, expected, atol=1e-12, rtol=0.0)


def test_quantizer_distances_match_central_differences():
    """The stop-gradient-free part of the objective must survive finite differencing.

    With the assignment held fixed, the commitment term is an ordinary smooth function
    of the latents, so central differences and autograd must agree closely. This checks
    the distance computation and the autograd plumbing without the stop-gradient that
    makes the full loss non-differenceable.
    """
    quantizer = identity_quantizer().double()
    torch.manual_seed(2)
    base = torch.randn(4, 8, dtype=torch.float64)
    codes = quantizer.codebook.weight.detach()[quantizer.assign(base)]

    def surrogate(values: torch.Tensor) -> torch.Tensor:
        projected = quantizer.projection(values)
        return quantizer.config.commitment * (projected - codes).pow(2).sum(dim=1).mean()

    variable = base.clone().requires_grad_(True)
    surrogate(variable).backward()

    step = 1e-6
    worst = 0.0
    for row in range(base.shape[0]):
        for column in range(base.shape[1]):
            ahead, behind = base.clone(), base.clone()
            ahead[row, column] += step
            behind[row, column] -= step
            numeric = float(surrogate(ahead).detach() - surrogate(behind).detach()) / (2 * step)
            worst = max(worst, abs(numeric - float(variable.grad[row, column])))
    assert worst < 1e-4, worst


def test_perplexity_spans_collapse_to_uniform_use():
    """One code in use gives perplexity 1; uniform use gives the codebook size."""
    quantizer = identity_quantizer()
    collapsed = quantizer._perplexity(torch.zeros(20, dtype=torch.long))
    assert float(collapsed) == pytest.approx(1.0, abs=1e-5)
    spread = quantizer._perplexity(torch.arange(5).repeat(4))
    assert float(spread) == pytest.approx(5.0, abs=1e-5)


def test_quantizer_rejects_empty_and_misshapen_input():
    """A zero-patch batch or a wrong width raises rather than returning a nan."""
    quantizer = identity_quantizer()
    with pytest.raises(ValueError, match="empty"):
        quantizer(torch.zeros(0, 8))
    with pytest.raises(ValueError, match=r"\[M, feature_dim\]"):
        quantizer(torch.zeros(3, 8, 1))


# --------------------------------------------------------------------------------------
# masking
# --------------------------------------------------------------------------------------


def test_mask_partitions_the_patches_at_the_requested_ratio():
    """Masked and visible must partition the table, with |Omega|/M = delta per chain."""
    patch_batch = torch.cat([torch.zeros(40, dtype=torch.long), torch.ones(60, dtype=torch.long)])
    generator = torch.Generator().manual_seed(0)
    mask = mask_patches(patch_batch, n_chains=2, ratio=0.5, generator=generator)

    assert bool((mask.masked | mask.visible).all())
    assert not bool((mask.masked & mask.visible).any())
    for chain, count in ((0, 40), (1, 60)):
        hidden = int(mask.masked[patch_batch == chain].sum())
        assert abs(hidden / count - 0.5) <= 1.0 / count


def test_mask_ratio_is_honoured_across_several_values():
    """Each chain hides round(delta * M) patches, to within one patch."""
    patch_batch = torch.zeros(50, dtype=torch.long)
    for ratio in (0.25, 0.5, 0.75):
        generator = torch.Generator().manual_seed(1)
        mask = mask_patches(patch_batch, 1, ratio, generator)
        assert abs(mask.n_masked - round(ratio * 50)) <= 1


def test_mask_always_leaves_context_and_a_target():
    """With two or more patches, at least one is hidden and at least one visible."""
    for count in (2, 3, 10):
        patch_batch = torch.zeros(count, dtype=torch.long)
        for ratio in (0.01, 0.99):
            generator = torch.Generator().manual_seed(2)
            mask = mask_patches(patch_batch, 1, ratio, generator)
            assert 1 <= mask.n_masked <= count - 1


def test_mask_is_reproducible_for_a_fixed_seed():
    """The same generator seed must give the same mask."""
    patch_batch = torch.zeros(30, dtype=torch.long)
    first = mask_patches(patch_batch, 1, 0.5, torch.Generator().manual_seed(3))
    again = mask_patches(patch_batch, 1, 0.5, torch.Generator().manual_seed(3))
    other = mask_patches(patch_batch, 1, 0.5, torch.Generator().manual_seed(4))
    torch.testing.assert_close(first.masked, again.masked)
    assert not torch.equal(first.masked, other.masked)


def test_mask_rejects_an_out_of_range_ratio():
    """Ratios outside (0, 1) raise rather than masking everything or nothing."""
    patch_batch = torch.zeros(10, dtype=torch.long)
    for ratio in (0.0, 1.0, -0.5):
        with pytest.raises(ValueError, match="ratio"):
            mask_patches(patch_batch, 1, ratio, torch.Generator())


# --------------------------------------------------------------------------------------
# objective B: reconstruction
# --------------------------------------------------------------------------------------


def test_chamfer_distance_vanishes_only_for_identical_sets():
    """Zero exactly when the sets coincide, strictly positive otherwise."""
    rng = np.random.default_rng(5)
    points = torch.tensor(rng.normal(size=(3, 8, 3)), dtype=torch.float64)
    torch.testing.assert_close(
        chamfer_distance(points, points.clone()),
        torch.zeros(3, dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )
    assert float(chamfer_distance(points, points + 1.0).min()) > 0.0


def test_chamfer_distance_of_a_known_translation():
    """Translating a set by d gives exactly 2 d^2 for a single-point set."""
    a = torch.zeros(1, 1, 3, dtype=torch.float64)
    b = torch.tensor([[[0.0, 0.0, 3.0]]], dtype=torch.float64)
    assert float(chamfer_distance(a, b)) == pytest.approx(18.0)


def test_chamfer_distance_is_symmetric():
    """The symmetric form must not depend on argument order."""
    rng = np.random.default_rng(6)
    a = torch.tensor(rng.normal(size=(2, 6, 3)), dtype=torch.float64)
    b = torch.tensor(rng.normal(size=(2, 6, 3)), dtype=torch.float64)
    torch.testing.assert_close(chamfer_distance(a, b), chamfer_distance(b, a))


def test_chamfer_distance_rejects_mismatched_shapes():
    """Point sets of different sizes raise instead of broadcasting silently."""
    with pytest.raises(ValueError, match="matching"):
        chamfer_distance(torch.zeros(2, 5, 3), torch.zeros(2, 6, 3))


def test_patch_targets_are_centred_and_averaged():
    """Targets must be patch-relative points and per-patch mean curvature/chemistry."""
    batch = build_batch(2)
    targets = patch_targets(batch)
    assert targets.points.shape == (batch.total_patches, TEST_CONFIG.patch_size, 3)
    assert targets.curvature.shape == (batch.total_patches,)
    assert targets.chemistry.shape == (batch.total_patches, 2)

    row = 0
    members = batch.patch_members[row]
    expected = batch.points[members] - batch.patch_centers[row]
    torch.testing.assert_close(targets.points[row], expected)
    torch.testing.assert_close(targets.curvature[row], batch.curvature[members].mean())


def test_patch_targets_are_translation_invariant():
    """Shifting the whole chain must leave the geometric targets unchanged."""
    batch = build_batch(1)
    shift = torch.tensor([5.0, -3.0, 2.0])
    moved = dataclasses.replace(
        batch, points=batch.points + shift, patch_centers=batch.patch_centers + shift
    )
    torch.testing.assert_close(patch_targets(batch).points, patch_targets(moved).points)


# --------------------------------------------------------------------------------------
# the weighted total
# --------------------------------------------------------------------------------------


def test_total_loss_applies_the_configured_weights():
    """The total must be the exact weighted sum of the three objectives."""
    config = dataclasses.replace(
        TEST_CONFIG, lambda_contrastive=2.0, lambda_reconstruct=3.0, lambda_vq=0.5
    )
    record = total_loss(
        config,
        contrastive=torch.tensor(1.0),
        reconstruct={"total": torch.tensor(2.0), "code": torch.tensor(2.0)},
        quantization=torch.tensor(4.0),
    )
    assert float(record.total) == pytest.approx(2.0 * 1.0 + 3.0 * 2.0 + 0.5 * 4.0)
    assert record.detached()["reconstruct_code"] == pytest.approx(2.0)


def test_total_loss_rejects_a_non_finite_term():
    """A diverged term must stop the step rather than corrupt the weights."""
    with pytest.raises(ValueError, match="not finite"):
        total_loss(
            TEST_CONFIG,
            contrastive=torch.tensor(float("nan")),
            reconstruct={"total": torch.tensor(1.0)},
            quantization=torch.tensor(1.0),
        )


def test_total_loss_requires_a_reconstruction_total():
    """A malformed objective-B dictionary raises instead of being partially summed."""
    with pytest.raises(ValueError, match="'total'"):
        total_loss(TEST_CONFIG, torch.tensor(1.0), {"code": torch.tensor(1.0)}, torch.tensor(1.0))


def test_loss_record_detaches_every_term():
    """Logged values must be plain floats, not graph-holding tensors."""
    record = LossRecord(
        total=torch.tensor(1.0, requires_grad=True),
        contrastive=torch.tensor(2.0),
        reconstruct=torch.tensor(3.0),
        quantization=torch.tensor(4.0),
        terms={"extra": torch.tensor(5.0)},
    )
    values = record.detached()
    assert values == {
        "total": 1.0,
        "contrastive": 2.0,
        "reconstruct": 3.0,
        "quantization": 4.0,
        "extra": 5.0,
    }
    assert all(isinstance(value, float) for value in values.values())


def test_default_configuration_matches_the_specification_appendix():
    """The shipped defaults must be the values the design document pins."""
    config = PretrainConfig()
    assert config.feature_dim == 128
    assert config.patch_size == 32
    assert config.downsample_ratio == 0.2
    assert config.atom_region_radius == 8.0
    assert config.mask_ratio == 0.5
    assert config.codebook_size == 1024
    assert config.code_dim == 64
    assert config.commitment == 0.25
    assert config.temperature == 0.1
    assert config.lambda_contrastive == 1.0
    assert config.lambda_reconstruct == 1.0
    assert config.lambda_vq == 1.0
    assert config.alpha_geo == 1.0
    assert config.alpha_chem == 1.0
    assert config.seed == 230224
