"""Exact-capacity local-feature controls for the immutable native-CA models."""
from __future__ import annotations

import torch
from torch import nn

from .native_ca import NativeCAPairModel
from .native_ca_experiment import initialized_model
from .residue_fusion import NodewiseMatchedUpdate


class HybridNodewiseControl(NativeCAPairModel):
    """Hybrid features and unchanged cross-attention; no local feature exchange.

    Native geometric descriptors still use the same within-partner graph and
    surface statistics. This control isolates learned neighbor-feature messages,
    not the availability of geometry or graph-derived scalar descriptors.
    """
    def __init__(self, dim=64, layers=2, heads=4):
        super().__init__("hybrid_graph", dim, layers, heads)
        self.variant = "hybrid_control"
        self.local_b = nn.ModuleList([NodewiseMatchedUpdate(dim) for _ in range(layers)])
        self.local_g = nn.ModuleList([NodewiseMatchedUpdate(dim) for _ in range(layers)])


def build_model(variant, seed, dim=64, layers=2):
    """Copy common initialization and map SAGE root/neighbor weights exactly."""
    if variant != "hybrid_control":
        return initialized_model(variant, seed, dim, layers)
    reference = initialized_model("hybrid_graph", seed, dim, layers)
    torch.manual_seed(seed)
    model = HybridNodewiseControl(dim, layers)
    state, common = model.state_dict(), reference.state_dict()
    for key in state:
        if key in common and state[key].shape == common[key].shape:
            state[key] = common[key]
    for partner in ("b", "g"):
        for layer in range(layers):
            base = f"local_{partner}.{layer}."
            state[base+"linear.weight"] = torch.cat([common[base+"lin_r.weight"],
                                                     common[base+"lin_l.weight"]], dim=1)
            state[base+"linear.bias"] = common[base+"lin_l.bias"]
    model.load_state_dict(state)
    return model
