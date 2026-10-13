"""Signed filters: identity gradients, both signs, invariance and true controls."""
import copy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from gnn_extensions.models import load_upstream_encoder
from gnn_extensions.signed_filters import (VARIANTS, AdaptiveSignedEdges, SignedPolynomial,
    SignedSurfaceModel, degree_matched_permutation)
from test_asep_surface_models import surface_pair


def ring(n=7):
    source = torch.arange(n)
    return torch.cat([torch.stack([source, source.roll(1)]), torch.stack([source, source.roll(-1)])], 1)


@pytest.mark.parametrize("kind", ("gpr", "fag"))
def test_zero_identity_nonzero_filter_gradients_and_same_input_gradient(kind):
    scores = torch.tensor([-2., 1., 3., -1., .5, -3., 2.], requires_grad=True)
    edges = ring()
    model = SignedPolynomial(3) if kind == "gpr" else AdaptiveSignedEdges()
    output = model(scores, edges) if kind == "gpr" else model(scores, edges, torch.ones(edges.shape[1])*4.)
    torch.testing.assert_close(output, scores, rtol=0, atol=0)
    output.square().mean().backward()
    reference = scores.detach().clone().requires_grad_()
    reference.square().mean().backward()
    torch.testing.assert_close(scores.grad, reference.grad, rtol=0, atol=0)
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.parameters())


def test_degree_matched_control_preserves_every_degree_and_is_label_free():
    edges = ring()
    first = degree_matched_permutation(edges, 7, "test")
    second = degree_matched_permutation(edges, 7, "test")
    assert torch.equal(first, second)
    assert not torch.equal(first, torch.arange(7))
    permuted = first[edges]
    for row in (0, 1):
        assert torch.equal(torch.bincount(edges[row], minlength=7), torch.bincount(permuted[row], minlength=7))


def test_polynomial_can_smooth_or_sharpen_and_preserves_constants():
    scores, edges = torch.tensor([0., 2.]), torch.tensor([[0, 1], [1, 0]])
    model = SignedPolynomial(1)
    with torch.no_grad():
        model.raw.fill_(1.)
    smooth = model(scores, edges)
    with torch.no_grad():
        model.raw.fill_(-1.)
    sharp = model(scores, edges)
    assert abs(smooth[1]-smooth[0]) < abs(scores[1]-scores[0]) < abs(sharp[1]-sharp[0])
    torch.testing.assert_close(model(torch.ones(2)*3., edges), torch.ones(2)*3., rtol=0, atol=0)


def test_adaptive_gates_both_signs_and_isolated_nodes():
    scores, edges = torch.tensor([-3., 3., 0.]), torch.tensor([[0, 1], [1, 0]])
    model = AdaptiveSignedEdges()
    with torch.no_grad():
        model.gate.weight[0, 1] = 2.
    gates = model.coefficients(scores, edges, torch.ones(2)*5.)
    assert gates.min() < 0 < gates.max()
    output = model(scores, edges, torch.ones(2)*5.)
    assert output[2] == scores[2]
    assert torch.isfinite(output).all()


def test_control_resampling_remains_identity_at_initialization():
    scores, edges = torch.randn(7), ring()
    model = SignedPolynomial(3)
    for identifier in ("first", "second"):
        permutation = degree_matched_permutation(edges, 7, identifier)
        torch.testing.assert_close(model(scores, permutation[edges]), scores, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ("gpr", "fag"))
def test_nonzero_filters_are_permutation_equivariant_and_geometry_invariant(kind):
    torch.manual_seed(43)
    scores, pos, edges = torch.randn(7), torch.randn(7, 3)*3., ring()
    lengths = (pos[edges[0]]-pos[edges[1]]).norm(dim=-1)
    model = SignedPolynomial(3) if kind == "gpr" else AdaptiveSignedEdges()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-.5, .5)
    expected = model(scores, edges) if kind == "gpr" else model(scores, edges, lengths)
    order = torch.randperm(7)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(7)
    moved = inverse[edges]
    actual = model(scores[order], moved) if kind == "gpr" else model(scores[order], moved, lengths)
    torch.testing.assert_close(actual, expected[order], atol=1e-6, rtol=1e-5)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3))
    transformed = pos@rotation+torch.randn(3)*10.
    changed_lengths = (transformed[edges[0]]-transformed[edges[1]]).norm(dim=-1)
    if kind == "fag":
        torch.testing.assert_close(model(scores, edges, changed_lengths), expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_surface_identity_label_boundary_and_batching(surface_pair, variant):
    encoder = load_upstream_encoder(Path(__file__).resolve().parents[1]/"tmp/reference-vqmae/src/models/surfformer_v1.py")
    surface_pair["signed_filter_permutation_g"] = degree_matched_permutation(surface_pair["edge_index_g"], len(surface_pair["x_g"]), "fixture")
    torch.manual_seed(14)
    model = SignedSurfaceModel(encoder, variant, dim=16).eval()
    torch.manual_seed(14)
    baseline = SignedSurfaceModel(encoder, "baseline", dim=16).eval()
    actual, expected = model(surface_pair), baseline(surface_pair)
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    changed = copy.deepcopy(surface_pair)
    changed["labels"] = changed["true_contact_edges"] = object()
    torch.testing.assert_close(model(changed)["node"], actual["node"], rtol=0, atol=0)
    pair = model.forward_batch([surface_pair, changed])
    torch.testing.assert_close(pair[0]["node"], actual["node"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(pair[0]["node"], pair[1]["node"], rtol=0, atol=0)


def test_matched_parameter_counts():
    encoder = load_upstream_encoder(Path(__file__).resolve().parents[1]/"tmp/reference-vqmae/src/models/surfformer_v1.py")
    counts = {variant: sum(parameter.numel() for parameter in SignedSurfaceModel(encoder, variant, 16).parameters()) for variant in VARIANTS}
    assert counts["gpr"] == counts["gpr_permuted"] == counts["baseline"]+3
    assert counts["fag"] == counts["fag_permuted"] == counts["baseline"]+5
