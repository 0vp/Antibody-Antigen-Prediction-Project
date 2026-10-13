"""Batched AsEP inference agrees with individual samples and preserves gradients."""
import copy

import pytest
import torch
from torch.nn import functional as F

from gnn_extensions.asep_batch import forward_batch
from gnn_extensions.asep_models import AsepModel, VARIANTS

torch.set_num_threads(2)


def samples():
    generator = torch.Generator().manual_seed(113)
    result = []
    for index, (nb, ng) in enumerate([(3, 7), (8, 4), (1, 11)]):
        result.append(dict(
            id=f'fixture_{index}', x_b=torch.randn(nb, 512, generator=generator),
            x_g=torch.randn(ng, 480, generator=generator),
            onehot_b=F.one_hot(torch.arange(nb) % 20, 20).float(),
            onehot_g=F.one_hot(torch.arange(ng) % 20, 20).float(),
            edge_index_b=torch.stack([torch.arange(nb), (torch.arange(nb)+1) % nb]),
            edge_index_g=torch.stack([torch.arange(ng), (torch.arange(ng)+1) % ng]),
            labels=dict(y_g=torch.zeros(ng)),
        ))
    return result


@pytest.mark.parametrize('variant', VARIANTS)
def test_variable_size_batch_matches_individual_outputs(variant):
    torch.manual_seed(31)
    model = AsepModel(variant, dim=16).eval()
    data = samples()
    with torch.no_grad():
        expected = [model(sample) for sample in data]
        actual = forward_batch(model, data)
    for before, after in zip(expected, actual):
        for key in ('node', 'contact'):
            torch.testing.assert_close(before[key], after[key], atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize('variant', ['node_mlp', 'attention_graph', 'paired_graph', 'paired_capacity', 'shuffled_graph'])
@pytest.mark.parametrize('features', ['plm', 'onehot'])
def test_padding_and_other_graphs_cannot_affect_first_sample(variant, features):
    torch.manual_seed(71)
    model = AsepModel(variant, dim=16, features=features).eval()
    data = samples()
    expected = forward_batch(model, data)[0]
    changed = copy.deepcopy(data)
    for sample in changed:
        del sample['labels']
    for partner in ('b', 'g'):
        changed[1][f'x_{partner}'] = torch.randn_like(changed[1][f'x_{partner}'])*200
        changed[1][f'onehot_{partner}'] = torch.randn_like(changed[1][f'onehot_{partner}'])*200
    actual = forward_batch(model, changed)[0]
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=1e-6, rtol=1e-6)
    reordered = forward_batch(model, list(reversed(data)))[-1]
    for key in expected:
        torch.testing.assert_close(reordered[key], expected[key], atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize('variant', ['node_graph', 'attention_graph', 'paired_graph', 'paired_capacity', 'shuffled_graph'])
def test_backward_matches_individual_sample_sum(variant):
    torch.manual_seed(53)
    individual = AsepModel(variant, dim=16).double()
    batched = copy.deepcopy(individual)
    data = samples()
    for sample in data:
        sample['x_b'] = sample['x_b'].double()
        sample['x_g'] = sample['x_g'].double()
    expected = [individual(sample) for sample in data]
    actual = forward_batch(batched, data)
    def loss(outputs):
        return sum(output['node'].square().mean()+output['contact'].square().mean() for output in outputs)
    loss(expected).backward()
    loss(actual).backward()
    for (name_before, parameter_before), (name_after, parameter_after) in zip(individual.named_parameters(), batched.named_parameters()):
        assert name_before == name_after
        assert parameter_before.grad is not None and parameter_after.grad is not None
        torch.testing.assert_close(parameter_before.grad, parameter_after.grad, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize('variant', ['node_graph', 'paired_graph', 'paired_capacity'])
def test_contact_derived_node_decoder_matches_unpadded_individual_outputs(variant):
    model = AsepModel(variant, dim=16, contact_node=True).eval()
    data = samples()
    expected = [model(sample) for sample in data]
    actual = forward_batch(model, data)
    for before, after in zip(expected, actual):
        torch.testing.assert_close(before['node'], after['node'], atol=2e-6, rtol=2e-6)


def test_empty_lists_and_out_of_sample_edges():
    model = AsepModel('node_graph', dim=16)
    assert forward_batch(model, []) == []
    data = samples()
    data[0]['edge_index_b'][0, 0] = len(data[0]['x_b'])
    with pytest.raises(ValueError, match='only their own sample'):
        forward_batch(model, data)
