from pathlib import Path
import importlib.util

import torch

from gnn_extensions.mpnn_features import encode_backbone
from gnn_extensions.mpnn_selected_context import encode_selected


def test_full_selection_reproduces_frozen_official_encoder_exactly():
    path = Path(__file__).resolve().parents[1]/"tmp/reference-proteinmpnn/protein_mpnn_utils.py"
    spec = importlib.util.spec_from_file_location("selected_context_test_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(81)
    model = module.ProteinMPNN(num_letters=21, node_features=16, edge_features=16, hidden_dim=16,
                              num_encoder_layers=2, num_decoder_layers=1, k_neighbors=5,
                              augment_eps=0., dropout=0.).eval()
    backbone = torch.randn(12, 4, 3)
    selected = torch.arange(12)
    assert torch.equal(encode_backbone(module, model, backbone), encode_selected(module, model, backbone, selected))


def test_subset_preserves_full_sequence_edge_positions():
    class Features:
        def __call__(self, x, mask, position, chain):
            assert position.tolist() == [[1, 4, 9]]
            assert mask.tolist() == [[1., 1., 1.]]
            return torch.ones(1, 3, 2, 4), torch.tensor([[[0, 1], [1, 2], [2, 0]]])

    class Model:
        features = Features()
        W_e = torch.nn.Identity()
        encoder_layers = []

    class Module:
        @staticmethod
        def gather_nodes(mask, indices):
            return mask[:, :, None].expand(-1, -1, 2, -1)

    value = encode_selected(Module(), Model(), torch.randn(10, 4, 3), torch.tensor([1, 4, 9]))
    assert value.shape == (3, 5)
