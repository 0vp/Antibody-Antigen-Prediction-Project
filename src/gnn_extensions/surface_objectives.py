"""Per-complex surface losses, including a Smooth-AP ranking hypothesis.

Smooth-AP is adapted from Brown et al. (ECCV 2020). Its original experiments
concern image retrieval, and do not establish an epitope-prediction gain.
The same hard training labels are used by both objectives; labels never become
model inputs. The soft patch targets remain under their original BCE objective.
"""
from __future__ import annotations

import math
from torch.nn import functional as F

from .ranking import smooth_ap_loss


def surface_loss(output, labels, objective="bce", ranking_weight=1., temperature=.2):
    if objective not in ("bce", "rank"):
        raise ValueError(f"Unknown objective: {objective}")
    if not math.isfinite(ranking_weight) or ranking_weight < 0:
        raise ValueError("Ranking weight must be finite and nonnegative")
    loss = F.binary_cross_entropy_with_logits(output["node"], labels["y_g"])
    loss = loss + F.binary_cross_entropy_with_logits(output["coarse"], labels["coarse_y_g"])
    if objective == "rank" and ranking_weight:
        loss = loss + ranking_weight*smooth_ap_loss(output["node"], labels["y_g"], temperature)
    return loss
