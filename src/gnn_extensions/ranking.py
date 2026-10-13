"""Per-protein ranking objective adapted from Smooth-AP (Brown et al., 2020).

Reference: https://arxiv.org/abs/2007.12163 (ECCV 2020, image retrieval).
This binary residue-ranking adaptation is a research hypothesis for epitopes;
the source paper does not establish a biological prediction improvement.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor


def smooth_ap_loss(logits: Tensor, labels: Tensor, temperature: float = .2) -> Tensor:
    """Return one minus a differentiable approximation of one protein's AP.

    For each positive residue, sigmoid(score_j - score_i) approximates whether
    residue j ranks above it. Precision at that positive is its soft rank among
    positives divided by its soft rank among all residues; averaging these
    precisions approximates AP. The temperature controls rank smoothing.

    The query's self comparison contributes sigmoid(0) = .5. Consequently,
    ``.5 + sum(comparisons)`` equals ``1 + sum(non-self comparisons)``; this
    avoids accidentally counting the query as 1.5 residues. Pairwise comparisons
    use O(number_of_positives * number_of_residues) memory, not O(N**2) when
    positives are sparse. Logits are used directly, preserving shift invariance.

    No-positive proteins have undefined AP and all-positive proteins have AP=1
    independently of ranking. Both return a differentiable zero ranking loss;
    a companion BCE objective can still provide classification gradients.
    ``labels`` must contain hard binary labels and match the 1-D logits.
    """
    if logits.ndim != 1 or labels.ndim != 1 or logits.shape != labels.shape:
        raise ValueError("logits and labels must be matching one-dimensional tensors")
    if not logits.is_floating_point():
        raise ValueError("logits must have a floating-point dtype")
    if labels.device != logits.device:
        raise ValueError("logits and labels must be on the same device")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and strictly positive")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("Smooth-AP requires binary labels")

    positive = labels.bool()
    if not positive.any() or positive.all():
        return logits.sum() * 0.

    positive_logits = logits[positive]
    comparisons = torch.sigmoid(
        (logits[None, :] - positive_logits[:, None]) / temperature
    )
    all_rank = .5 + comparisons.sum(dim=1)
    positive_rank = .5 + comparisons[:, positive].sum(dim=1)
    return 1. - (positive_rank / all_rank).mean()

