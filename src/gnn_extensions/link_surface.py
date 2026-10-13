"""Explicit paratope--epitope link supervision and a graph contact decoder.

Inspired by AsEP/WALLE's bipartite formulation (Liu et al., NeurIPS 2024).
Unlike known-contact message passing, the complete pairwise score matrix is
predicted from separately constructed proteins. True cross-protein edges are
training targets only, and cannot affect inference.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .asep_surface_models import SurfSurfaceModel
from .asep_surface_batch import forward_surface_batch


VARIANTS = ("baseline", "link_baseline", "link_control", "link_graph")


class LinkSurfaceModel(nn.Module):
    def __init__(self, encoder_class, variant="link_graph", dim=64, initial_gate=0.):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown link variant: {variant}")
        self.variant = variant
        mode = {"baseline": "baseline", "link_baseline": "baseline",
                "link_control": "coupled_capacity", "link_graph": "coupled_graph"}[variant]
        self.base = SurfSurfaceModel(encoder_class, mode, dim=dim)
        self.link_gate = None if variant == "baseline" else nn.Parameter(torch.tensor(float(initial_gate)))
        self.link_bias = None if variant == "baseline" else nn.Parameter(torch.zeros(()))

    def forward(self, sample):
        return self.forward_batch([sample])[0]

    def forward_batch(self, samples):
        outputs = forward_surface_batch(self.base, samples)
        if self.link_gate is not None:
            for output in outputs:
                # A length-normalized soft maximum represents compatible CDR
                # partners without the uncontrolled size bias of noisy-OR.
                contact = output["contact"]
                compatibility = torch.logsumexp(contact, dim=0)-math.log(contact.shape[0])
                output["node"] = output["node"]+self.link_gate.tanh()*(compatibility+self.link_bias)
        return outputs


def link_loss(output, labels, contact_weight=.25):
    if not math.isfinite(contact_weight) or contact_weight < 0:
        raise ValueError("Contact weight must be finite and nonnegative")
    loss = F.binary_cross_entropy_with_logits(output["node"], labels["y_g"])
    loss = loss+F.binary_cross_entropy_with_logits(output["coarse"], labels["coarse_y_g"])
    if contact_weight:
        target = torch.zeros_like(output["contact"], dtype=torch.bool)
        edges = labels["edge_index_bg"]
        target[edges[0], edges[1]] = True
        # Equal class mass per complex; handle degenerate cases explicitly.
        terms = []
        if target.any():
            terms.append(F.softplus(-output["contact"][target]).mean())
        if (~target).any():
            terms.append(F.softplus(output["contact"][~target]).mean())
        loss = loss+contact_weight*torch.stack(terms).mean()
    return loss
