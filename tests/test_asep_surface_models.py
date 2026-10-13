"""Surface transfer checks: supervision boundary, geometry and matched controls."""
import copy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from gnn_extensions.asep_surface_models import SURFACE_VARIANTS, SurfSurfaceModel
from gnn_extensions.models import load_upstream_encoder

torch.set_num_threads(2)


@pytest.fixture
def encoder_class():
    root = Path(__file__).resolve().parents[1]
    return load_upstream_encoder(root / "tmp/reference-vqmae/src/models/surfformer_v1.py")


@pytest.fixture
def surface_pair():
    torch.manual_seed(1024)
    sample = {"id": "fixture", "labels": {"y_g": torch.randint(0, 2, (11,)).float()}}
    for partner, n, dim, points, patches in (("g", 11, 480, 23, 6), ("b", 7, 512, 17, 4)):
        owner = torch.arange(points) % n
        node_pos = torch.randn(n, 3) * 3
        sample[f"x_{partner}"] = torch.randn(n, dim)
        sample[f"node_pos_{partner}"] = node_pos
        sample[f"edge_index_{partner}"] = torch.stack([torch.arange(n), (torch.arange(n) + 1) % n])
        sample["ag_surface" if partner == "g" else "ab_surface"] = {
            "pos": node_pos[owner] + torch.randn(points, 3) * .2,
            "normal": F.normalize(torch.randn(points, 3), dim=-1),
            "x_native25": torch.randn(points, 25), "owner": owner,
            "patch_index": torch.arange(patches),
        }
    return sample


def open_fusion_gates(model):
    if model.fusion_b is not None:
        with torch.no_grad():
            model.fusion_b.point_gate.fill_(.4)
            model.fusion_g.point_gate.fill_(.4)


@pytest.mark.parametrize("variant", SURFACE_VARIANTS)
def test_labels_excluded_conditioning_and_gradients(encoder_class, surface_pair, variant):
    torch.manual_seed(14)
    model = SurfSurfaceModel(encoder_class, variant, dim=16).eval()
    open_fusion_gates(model)
    expected = model(surface_pair)
    changed = copy.deepcopy(surface_pair)
    del changed["labels"]
    actual = model(changed)
    assert expected["node"].shape == (11,)
    assert expected["coarse"].shape == (6,)
    assert expected["contact"].shape == (7, 11)
    assert all(torch.equal(expected[key], actual[key]) for key in expected)
    changed["x_b"] = torch.randn_like(changed["x_b"]) * 3
    assert not torch.allclose(expected["node"], model(changed)["node"], atol=1e-6)
    loss = F.binary_cross_entropy_with_logits(expected["node"], surface_pair["labels"]["y_g"])
    loss = loss + expected["coarse"].square().mean()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if model.fusion_g is not None:
        assert next(model.fusion_g.updates[0].parameters()).grad.abs().sum() > 0
    if model.coupled is not None:
        assert next(model.coupled.local_g[0].parameters()).grad.abs().sum() > 0


@pytest.mark.parametrize("variant", SURFACE_VARIANTS)
def test_independent_partner_rigid_transforms(encoder_class, surface_pair, variant):
    torch.manual_seed(18)
    model = SurfSurfaceModel(encoder_class, variant, dim=16).eval()
    open_fusion_gates(model)
    expected = model(surface_pair)
    changed = copy.deepcopy(surface_pair)
    for partner, surface_key in (("g", "ag_surface"), ("b", "ab_surface")):
        rotation, _ = torch.linalg.qr(torch.randn(3, 3))
        translation = torch.randn(3) * 7
        changed[f"node_pos_{partner}"] = changed[f"node_pos_{partner}"] @ rotation + translation
        changed[surface_key]["pos"] = changed[surface_key]["pos"] @ rotation + translation
        changed[surface_key]["normal"] = changed[surface_key]["normal"] @ rotation
    actual = model(changed)
    for key in ("node", "coarse", "contact"):
        torch.testing.assert_close(expected[key], actual[key], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("variant", SURFACE_VARIANTS)
def test_residue_point_and_patch_permutations(encoder_class, surface_pair, variant):
    torch.manual_seed(29)
    model = SurfSurfaceModel(encoder_class, variant, dim=16).eval()
    open_fusion_gates(model)
    expected = model(surface_pair)
    changed = copy.deepcopy(surface_pair)
    residue_permutations, patch_permutations = {}, {}
    for partner, surface_key in (("g", "ag_surface"), ("b", "ab_surface")):
        surface = surface_pair[surface_key]
        residue_perm = torch.randperm(len(surface_pair[f"x_{partner}"]))
        residue_inverse = torch.argsort(residue_perm)
        point_perm = torch.randperm(len(surface["pos"]))
        point_inverse = torch.argsort(point_perm)
        patch_perm = torch.randperm(len(surface["patch_index"]))
        residue_permutations[partner], patch_permutations[partner] = residue_perm, patch_perm
        changed[f"x_{partner}"] = surface_pair[f"x_{partner}"][residue_perm]
        changed[f"node_pos_{partner}"] = surface_pair[f"node_pos_{partner}"][residue_perm]
        changed[f"edge_index_{partner}"] = residue_inverse[surface_pair[f"edge_index_{partner}"]]
        for key in ("pos", "normal", "x_native25"):
            changed[surface_key][key] = surface[key][point_perm]
        changed[surface_key]["owner"] = residue_inverse[surface["owner"][point_perm]]
        changed[surface_key]["patch_index"] = point_inverse[surface["patch_index"][patch_perm]]
    actual = model(changed)
    torch.testing.assert_close(expected["node"][residue_permutations["g"]], actual["node"], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(expected["coarse"][patch_permutations["g"]], actual["coarse"], atol=2e-6, rtol=2e-6)
    contacts = expected["contact"][residue_permutations["b"]][:, residue_permutations["g"]]
    torch.testing.assert_close(contacts, actual["contact"], atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("graph_variant, control", [("graph_fusion", "fusion_mlp"),
                                                    ("coupled_graph", "coupled_capacity")])
def test_graph_and_control_have_equal_size(encoder_class, graph_variant, control):
    graph = SurfSurfaceModel(encoder_class, graph_variant, dim=16)
    mlp = SurfSurfaceModel(encoder_class, control, dim=16)
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in mlp.parameters())


@pytest.mark.parametrize("variant", ["graph_fusion", "fusion_mlp"])
def test_fusion_zero_gate_preserves_dense_and_coarse_baseline(encoder_class, surface_pair, variant):
    torch.manual_seed(10)
    baseline = SurfSurfaceModel(encoder_class, "baseline", dim=16).eval()
    torch.manual_seed(10)
    fusion = SurfSurfaceModel(encoder_class, variant, dim=16, fusion_identity_init=True).eval()
    expected, actual = baseline(surface_pair), fusion(surface_pair)
    assert torch.equal(expected["node"], actual["node"])
    assert torch.equal(expected["coarse"], actual["coarse"])

