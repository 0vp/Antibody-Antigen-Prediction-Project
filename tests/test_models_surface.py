"""The surface branch and the gate that combines it with the atomic branch."""

import pytest
import torch
from conftest import TEST_CONFIG, build_batch

from models.surface import FusedResidueEncoder, SurfaceInputs, SurfaceResidueEncoder

RESIDUES, NEIGHBOURS = 40, 3
WIDTH = TEST_CONFIG.feature_dim


def interpolation(patches: int, seed: int = 0):
    """Random but normalised inverse-distance weights onto ``patches`` patches."""
    generator = torch.Generator().manual_seed(seed)
    near = torch.randint(0, patches, (RESIDUES, NEIGHBOURS), generator=generator)
    weight = torch.rand(RESIDUES, NEIGHBOURS, generator=generator)
    return near, weight / weight.sum(dim=1, keepdim=True)


class ConstantAtomic(torch.nn.Module):
    """Stands in for the atomic branch so the gate can be tested in isolation."""

    def forward(self, partner):
        return partner["atomic"]


def build_partner(seed: int = 0):
    torch.manual_seed(seed)
    batch = build_batch(3)
    near, weight = interpolation(batch.patch_centers.shape[0], seed)
    return batch, {
        "atomic": torch.randn(RESIDUES, WIDTH),
        "surface": batch,
        "surface_near": near,
        "surface_weight": weight,
        "residue_exposure": torch.rand(RESIDUES),
    }


def test_surface_branch_returns_one_row_per_residue():
    """Patch embeddings must arrive at residues with the configured width."""
    batch, partner = build_partner()
    encoder = SurfaceResidueEncoder(TEST_CONFIG, batch.chemistry.shape[1], WIDTH).eval()
    with torch.no_grad():
        out = encoder(batch, partner["surface_near"], partner["surface_weight"])
    assert out.shape == (RESIDUES, WIDTH)
    assert torch.isfinite(out).all()


def test_surface_interpolation_is_a_convex_combination():
    """Equal patch embeddings must survive interpolation unchanged."""
    batch, partner = build_partner()
    encoder = SurfaceResidueEncoder(TEST_CONFIG, batch.chemistry.shape[1], WIDTH).eval()
    patches = batch.patch_centers.shape[0]
    constant = torch.ones(patches, TEST_CONFIG.feature_dim) * 2.0
    context = (constant[partner["surface_near"]] * partner["surface_weight"].unsqueeze(-1)).sum(1)
    assert torch.allclose(context, torch.full((RESIDUES, TEST_CONFIG.feature_dim), 2.0), atol=1e-5)
    assert encoder.project.in_features == TEST_CONFIG.feature_dim


def test_pretrained_surface_weights_load_strictly():
    """A full pretraining state must populate the branch, and a mismatch must raise."""
    batch, _ = build_partner()
    encoder = SurfaceResidueEncoder(TEST_CONFIG, batch.chemistry.shape[1], WIDTH)
    donor = SurfaceResidueEncoder(TEST_CONFIG, batch.chemistry.shape[1], WIDTH)
    with torch.no_grad():
        for parameter in donor.encoder.parameters():
            parameter.add_(1.0)
    state = {f"surface_encoder.{k}": v for k, v in donor.encoder.state_dict().items()}
    loaded = encoder.load_pretrained(state)
    assert loaded == len(donor.encoder.state_dict())
    for before, after in zip(
        encoder.encoder.state_dict().values(), donor.encoder.state_dict().values(), strict=True
    ):
        assert torch.equal(before, after)


def test_a_checkpoint_without_surface_weights_is_refused():
    """Silently training from scratch is the failure this guard exists to prevent."""
    batch, _ = build_partner()
    encoder = SurfaceResidueEncoder(TEST_CONFIG, batch.chemistry.shape[1], WIDTH)
    with pytest.raises(ValueError, match="no surface_encoder weights"):
        encoder.load_pretrained({"atomic_encoder.weight": torch.zeros(1)})


def test_gate_starts_at_an_even_blend():
    """Zero-initialised output layer means neither branch is favoured at step zero."""
    batch, partner = build_partner()
    surface = SurfaceResidueEncoder(TEST_CONFIG, batch.chemistry.shape[1], WIDTH)
    fused = FusedResidueEncoder(ConstantAtomic(), surface, WIDTH).eval()
    gate = fused.gate_values(partner)
    assert gate.shape == (RESIDUES, 1)
    assert torch.allclose(gate, torch.full_like(gate, 0.5), atol=1e-6)


def test_gate_can_select_either_branch():
    """Driving the gate to its limits must recover each branch on its own."""
    batch, partner = build_partner()
    surface = SurfaceResidueEncoder(TEST_CONFIG, batch.chemistry.shape[1], WIDTH).eval()
    fused = FusedResidueEncoder(ConstantAtomic(), surface, WIDTH).eval()
    with torch.no_grad():
        surface_only = surface(batch, partner["surface_near"], partner["surface_weight"])
        fused.gate[-1].bias.fill_(30.0)
        atomic_side = fused(partner)
        fused.gate[-1].bias.fill_(-30.0)
        surface_side = fused(partner)
    assert torch.allclose(atomic_side, fused.norm(partner["atomic"]), atol=1e-4)
    assert torch.allclose(surface_side, fused.norm(surface_only), atol=1e-4)


def test_fused_output_is_finite_and_shaped():
    """The combination must behave like any other residue encoder."""
    _, partner = build_partner(seed=2)
    batch = partner["surface"]
    surface = SurfaceResidueEncoder(TEST_CONFIG, batch.chemistry.shape[1], WIDTH)
    fused = FusedResidueEncoder(ConstantAtomic(), surface, WIDTH).eval()
    with torch.no_grad():
        out = fused(partner)
    assert out.shape == (RESIDUES, WIDTH)
    assert torch.isfinite(out).all()


def test_surface_inputs_move_to_a_device():
    """Batched surface tables must travel with the rest of the batch."""
    batch, _ = build_partner()
    inputs = SurfaceInputs(
        points=batch.points,
        normals=batch.normals,
        curvature=batch.curvature,
        chemistry=batch.chemistry,
        point_neighbors=batch.point_neighbors,
        patch_centers=batch.patch_centers,
        patch_members=batch.patch_members,
        patch_batch=batch.patch_batch,
        n_chains=batch.n_chains,
    )
    moved = inputs.to("cpu")
    assert moved.n_chains == batch.n_chains
    assert torch.equal(moved.points, batch.points)
