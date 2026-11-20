"""Objective A: local cross-modal InfoNCE between patches and their atomic regions.

Each surface patch embedding is pulled toward the embedding of the atoms beneath it and
pushed away from every other patch's region in the batch, in both directions:

    L_A = -(1/2M) sum_m [ log softmax_m( sim(h_m, rho_.)/tau )
                        + log softmax_m( sim(rho_m, h_.)/tau ) ]

Reference values a reader can check: with uninformative embeddings every logit is equal
and ``L_A = log M``; with a dominant diagonal ``L_A -> 0``.

This is the cheap, collapse-resistant half of the pretraining signal. Negatives are
drawn from the whole batch, including other chains, because two patches on different
proteins should be told apart just as much as two on the same one.
"""

import torch
import torch.nn.functional as F
from torch import Tensor


def info_nce(
    patch_features: Tensor, region_features: Tensor, temperature: float, valid: Tensor | None = None
) -> Tensor:
    """Symmetric cross-modal InfoNCE over a batch of paired embeddings.

    Input: ``[M, D]`` patch embeddings, ``[M, D]`` atomic region embeddings aligned row
    for row, the temperature, and an optional ``[M]`` boolean selecting the rows whose
    pairing is meaningful. Output: a scalar.

    Rows excluded by ``valid`` take part neither as anchors nor as negatives, so a patch
    whose atomic region is empty cannot be used as a spurious hard negative.
    """
    if patch_features.shape != region_features.shape:
        raise ValueError("patch and region embeddings must have the same shape")
    if patch_features.ndim != 2:
        raise ValueError("embeddings must be [M, D]")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if valid is not None:
        patch_features = patch_features[valid]
        region_features = region_features[valid]
    count = patch_features.shape[0]
    if count < 2:
        raise ValueError("InfoNCE needs at least two usable patches")

    patches = F.normalize(patch_features, dim=1)
    regions = F.normalize(region_features, dim=1)
    logits = patches @ regions.t() / temperature
    targets = torch.arange(count, device=logits.device)
    # Rows compare one patch against every region; columns do the reverse.
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))


def alignment_accuracy(
    patch_features: Tensor, region_features: Tensor, valid: Tensor | None = None
) -> Tensor:
    """Fraction of patches whose own region is its nearest by cosine similarity.

    A diagnostic, not an objective: it reads as chance (``1/M``) at initialisation and
    rises as objective A takes hold, which makes a stalled run obvious in the logs.
    """
    if valid is not None:
        patch_features = patch_features[valid]
        region_features = region_features[valid]
    if patch_features.shape[0] < 1:
        return torch.zeros((), device=patch_features.device)
    patches = F.normalize(patch_features, dim=1)
    regions = F.normalize(region_features, dim=1)
    best = (patches @ regions.t()).argmax(dim=1)
    targets = torch.arange(best.shape[0], device=best.device)
    return (best == targets).float().mean()
