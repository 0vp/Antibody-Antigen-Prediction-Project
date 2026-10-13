import torch

from gnn_extensions.graph_propagation import propagate


def test_propagation_identity_constants_disconnected_and_gradients():
    scores = torch.tensor([.1, .9, .4], requires_grad=True)
    edges = torch.tensor([[0, 1], [1, 0]])
    pos = torch.tensor([[0., 0., 0.], [1., 0., 0.], [5., 0., 0.]])
    torch.testing.assert_close(propagate(scores, edges, pos, restart=1.), scores)
    out = propagate(scores, edges, pos)
    torch.testing.assert_close(out[2], scores[2])
    assert out[0] > scores[0] and out[1] < scores[1]
    constants = torch.ones(3)*.7
    torch.testing.assert_close(propagate(constants, edges, pos), constants)
    out.square().sum().backward()
    assert torch.isfinite(scores.grad).all() and scores.grad.abs().sum() > 0


def test_propagation_permutation_and_rigid_invariance():
    torch.manual_seed(8)
    scores, pos = torch.rand(5), torch.randn(5, 3)
    edges = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
    expected = propagate(scores, edges, pos)
    permutation = torch.randperm(5)
    inverse = torch.argsort(permutation)
    torch.testing.assert_close(propagate(scores[permutation], inverse[edges], pos[permutation]), expected[permutation])
    rotation, _ = torch.linalg.qr(torch.randn(3, 3))
    torch.testing.assert_close(propagate(scores, edges, pos@rotation+10), expected)
