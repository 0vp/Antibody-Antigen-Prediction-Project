"""Surface batch equality, padding isolation, and gradient preservation."""
import copy

import pytest
import torch
from torch.nn import functional as F

from gnn_extensions.asep_surface_batch import forward_surface_batch
from gnn_extensions.asep_surface_models import SURFACE_VARIANTS, SurfSurfaceModel
from test_asep_surface_models import encoder_class, open_fusion_gates, surface_pair


def varied_samples(first, variable_points=False):
    generator = torch.Generator().manual_seed(272)
    result = [copy.deepcopy(first)]
    for index, (nb, ng) in enumerate([(9, 5), (1, 13)]):
        sample = dict(id=f'fixture_{index}', labels={'y_g': torch.zeros(ng)})
        for partner, n, dim, key in [('b', nb, 512, 'ab_surface'), ('g', ng, 480, 'ag_surface')]:
            reference = first[key]
            count = len(reference['pos'])
            if variable_points:
                count = 9 if index == 0 else count+4
            owner = torch.arange(count) % n
            pos = torch.randn(n, 3, generator=generator)*3
            sample[f'x_{partner}'] = torch.randn(n, dim, generator=generator)
            sample[f'node_pos_{partner}'] = pos
            sample[f'edge_index_{partner}'] = torch.stack([torch.arange(n), (torch.arange(n)+1) % n])
            sample[key] = dict(pos=pos[owner]+torch.randn(count, 3, generator=generator)*.2,
                               normal=F.normalize(torch.randn(count, 3, generator=generator), dim=-1),
                               x_native25=torch.randn(count, 25, generator=generator), owner=owner,
                               patch_index=torch.arange(len(reference['patch_index'])))
        result.append(sample)
    return result


@pytest.mark.parametrize('variant', SURFACE_VARIANTS)
@pytest.mark.parametrize('variable_points', [False, True])
def test_surface_batch_matches_single_forward(encoder_class, surface_pair, variant, variable_points):
    torch.manual_seed(151)
    model = SurfSurfaceModel(encoder_class, variant, dim=16, patch_layers=2).eval()
    open_fusion_gates(model)
    data = varied_samples(surface_pair, variable_points)
    with torch.no_grad():
        expected = [model(sample) for sample in data]
        actual = forward_surface_batch(model, data)
    for before, after in zip(expected, actual):
        assert torch.equal(before['group_index'], after['group_index'])
        for key in ('node', 'coarse', 'contact'):
            torch.testing.assert_close(before[key], after[key], atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize('variant', SURFACE_VARIANTS)
def test_surface_batch_padding_isolation_and_label_boundary(encoder_class, surface_pair, variant):
    model = SurfSurfaceModel(encoder_class, variant, dim=16).eval()
    open_fusion_gates(model)
    data = varied_samples(surface_pair)
    expected = forward_surface_batch(model, data)[0]
    changed = copy.deepcopy(data)
    for sample in changed:
        del sample['labels']
    for partner in ('b', 'g'):
        changed[1][f'x_{partner}'] = torch.randn_like(changed[1][f'x_{partner}'])*300
    actual = forward_surface_batch(model, changed)[0]
    for key in ('node', 'coarse', 'contact'):
        torch.testing.assert_close(expected[key], actual[key], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('variant', SURFACE_VARIANTS)
def test_surface_batch_backward_matches_single_forward_sum(encoder_class, surface_pair, variant):
    torch.manual_seed(262)
    individual = SurfSurfaceModel(encoder_class, variant, dim=16).double()
    open_fusion_gates(individual)
    batched = copy.deepcopy(individual)
    data = varied_samples(surface_pair)
    for sample in data:
        for key in ('x_b', 'x_g', 'node_pos_b', 'node_pos_g'):
            sample[key] = sample[key].double()
        for partner in ('ab_surface', 'ag_surface'):
            for key in ('pos', 'normal', 'x_native25'):
                sample[partner][key] = sample[partner][key].double()
    expected = [individual(sample) for sample in data]
    actual = forward_surface_batch(batched, data)
    def objective(outputs):
        return sum(output['node'].square().mean()+output['coarse'].square().mean()+output['contact'].square().mean()
                   for output in outputs)
    objective(expected).backward()
    objective(actual).backward()
    for (name, before), (name_after, after) in zip(individual.named_parameters(), batched.named_parameters()):
        assert name == name_after
        if before.grad is None:
            assert after.grad is None
        else:
            torch.testing.assert_close(before.grad, after.grad, atol=2e-9, rtol=2e-8)


def test_unequal_patch_counts_fall_back_to_unchanged_model(encoder_class, surface_pair):
    model = SurfSurfaceModel(encoder_class, 'coupled_graph', dim=16).eval()
    data = varied_samples(surface_pair)
    data[1]['ag_surface']['patch_index'] = data[1]['ag_surface']['patch_index'][:-1]
    expected = [model(sample) for sample in data]
    actual = forward_surface_batch(model, data)
    assert all(torch.equal(before[key], after[key]) for before, after in zip(expected, actual) for key in before)
    assert forward_surface_batch(model, []) == []
