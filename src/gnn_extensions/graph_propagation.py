"""Personalized prediction propagation on independently constructed graphs.

This uses row-stochastic distance-weighted propagation, inspired by APPNP
(Gasteiger et al., ICLR 2019). It is not the original symmetric-normalized
APPNP operator. Restart retains the residue's own prediction at every step.
No true labels or antibody--antigen contact edges enter this operator.
"""
from __future__ import annotations

import torch


def propagate(scores, edge_index, pos, restart=.5, steps=10, distance_scale=8., self_weight=1.):
    if not 0 <= restart <= 1 or steps < 0 or distance_scale <= 0 or self_weight <= 0:
        raise ValueError("Invalid propagation configuration")
    source, target = edge_index
    distance = (pos[source]-pos[target]).norm(dim=-1)
    weight = torch.exp(-(distance/distance_scale).square())
    degree = scores.new_full((len(scores),), float(self_weight)).index_add_(0, target, weight)
    current = scores
    for _ in range(steps):
        messages = scores.new_zeros(scores.shape).index_add_(0, target, weight*current[source])
        average = (self_weight*current+messages)/degree
        current = restart*scores+(1-restart)*average
    return current
