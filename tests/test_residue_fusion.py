"""Behavioral checks for label-free residue/surface fusion, without training."""
import pytest
import torch

from gnn_extensions.residue_fusion import ResidueSurfaceFusion

torch.set_num_threads(2)


def example():
    torch.manual_seed(110)
    points = torch.randn(7, 9)
    residues = torch.randn(5, 13)
    owner = torch.tensor([0, 0, 1, 2, 2, 3, 3])
    edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    return points, residues, owner, edges


def test_control_has_exactly_equal_trainable_parameter_count():
    graph = ResidueSurfaceFusion(9, 13, 11, layers=3, mode='graph')
    control = ResidueSurfaceFusion(9, 13, 11, layers=3, mode='mlp')
    assert sum(p.numel() for p in graph.parameters()) == sum(p.numel() for p in control.parameters())
    assert sum(p.numel() for p in graph.updates.parameters()) == sum(p.numel() for p in control.updates.parameters())


@pytest.mark.parametrize('mode', ['graph', 'mlp'])
def test_zero_gate_preserves_upstream_points_and_handles_unobserved_residue(mode):
    points, residues, owner, edges = example()
    model = ResidueSurfaceFusion(9, 13, hidden_dim=11, mode=mode)
    output = model(points, residues, owner, edges)
    assert torch.equal(output['point'], points)
    assert output['residue'].shape == (5, 11)
    assert torch.isfinite(output['residue']).all()
    assert output['surface_count'].tolist() == [2, 1, 2, 2, 0]
    empty = model(points[:0], residues, owner[:0], edges)
    assert empty['point'].shape == (0, 9)
    assert torch.isfinite(empty['residue']).all()


@pytest.mark.parametrize('mode', ['graph', 'mlp'])
def test_point_and_residue_permutation_equivariance(mode):
    points, residues, owner, edges = example()
    model = ResidueSurfaceFusion(9, 13, hidden_dim=11, mode=mode, identity_init=False).eval()
    expected = model(points, residues, owner, edges)
    p = torch.tensor([3, 0, 5, 1, 6, 2, 4])
    r = torch.tensor([4, 2, 0, 3, 1])
    inverse = torch.argsort(r)
    actual = model(points[p], residues[r], inverse[owner[p]], inverse[edges])
    torch.testing.assert_close(actual['point'], expected['point'][p], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual['residue'], expected['residue'][r], atol=1e-6, rtol=1e-6)


def test_graph_transmits_nonlocal_residue_context_and_control_ignores_edges():
    points, residues, owner, edges = example()
    # Residue 4 owns no point and is disconnected in the original graph. Its
    # feature change can affect residue 1 only after adding an explicit 4->1 edge.
    connected = torch.cat([edges, torch.tensor([[4], [1]])], dim=1)
    changed = residues.clone()
    changed[4] += torch.arange(13).float()*3
    for mode in ['graph', 'mlp']:
        torch.manual_seed(213)
        model = ResidueSurfaceFusion(9, 13, 11, layers=1, mode=mode, identity_init=False).eval()
        before = model(points, residues, owner, connected)
        after = model(points, changed, owner, connected)
        difference = (before['point'][2]-after['point'][2]).abs().max()
        if mode == 'graph':
            assert difference > 1e-5
        else:
            assert torch.equal(before['point'], after['point'])
            without = model(points, residues, owner, edges)
            assert torch.equal(before['point'], without['point'])
            assert torch.equal(before['residue'], without['residue'])


@pytest.mark.parametrize('mode', ['graph', 'mlp'])
def test_disjoint_batch_matches_separate_calls_and_backpropagates(mode):
    points, residues, owner, edges = example()
    model = ResidueSurfaceFusion(9, 13, 11, mode=mode, identity_init=False).eval()
    alone = model(points, residues, owner, edges)
    batch_points = torch.cat([points, points*2+1]).requires_grad_()
    batch_residues = torch.cat([residues, residues*3-1]).requires_grad_()
    batch_owner = torch.cat([owner, owner+5])
    batch_edges = torch.cat([edges, edges+5], dim=1)
    pb = torch.tensor([0]*7+[1]*7)
    rb = torch.tensor([0]*5+[1]*5)
    batched = model(batch_points, batch_residues, batch_owner, batch_edges, pb, rb)
    torch.testing.assert_close(batched['point'][:7], alone['point'], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(batched['residue'][:5], alone['residue'], atol=1e-6, rtol=1e-6)
    (batched['point'].square().mean()+batched['residue'].square().mean()).backward()
    assert torch.isfinite(batch_points.grad).all() and batch_points.grad.abs().sum() > 0
    assert torch.isfinite(batch_residues.grad).all() and batch_residues.grad.abs().sum() > 0
    assert model.point_gate.grad.abs() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_rejects_cross_partner_ownership_or_edges_in_a_disjoint_batch():
    points, residues, owner, edges = example()
    model = ResidueSurfaceFusion(9, 13)
    pb = torch.zeros(7, dtype=torch.long)
    rb = torch.tensor([0, 0, 0, 0, 1])
    invalid_owner = owner.clone()
    invalid_owner[0] = 4
    with pytest.raises(ValueError, match='ownership crosses batch'):
        model(points, residues, invalid_owner, edges, pb, rb)
    invalid_edges = torch.cat([edges, torch.tensor([[4], [1]])], dim=1)
    with pytest.raises(ValueError, match='edge across batch'):
        model(points, residues, owner, invalid_edges, pb, rb)
    with pytest.raises(ValueError, match='out-of-range residue'):
        model(points, residues, owner+10, edges)
