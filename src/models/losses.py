"""Joint epitope and contact objective.

Following the proposals, the supervised objective is

    L = L_contact + lambda * L_epitope

with both terms masked by an explicit missingness policy. Observed contacts are
reliable positives, but a residue with missing atoms can hide a contact, so a
negative is only scored where the chosen policy says a negative is meaningful.
Setting ``contact_weight`` to zero recovers the epitope-only ablation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class LossConfig:
    epitope_weight: float = 1.0
    contact_weight: float = 1.0
    # None computes the ratio from the batch; a float pins it across runs.
    epitope_pos_weight: float | None = None
    contact_pos_weight: float | None = 50.0
    max_pos_weight: float = 100.0


def _masked_bce(
    logits: Tensor,
    targets: Tensor,
    mask: Tensor,
    pos_weight: float | None,
    max_pos_weight: float,
) -> tuple[Tensor, Tensor]:
    """Mean binary cross-entropy over masked entries, plus the scored count."""
    support = mask.sum()
    if support == 0:
        return logits.sum() * 0.0, support
    selected = mask.bool()
    chosen_logits = logits[selected]
    chosen_targets = targets[selected].to(chosen_logits.dtype)
    if pos_weight is None:
        positives = chosen_targets.sum()
        negatives = chosen_targets.numel() - positives
        weight = (negatives / positives.clamp(min=1.0)).clamp(max=max_pos_weight)
    else:
        weight = torch.tensor(pos_weight, device=logits.device, dtype=chosen_logits.dtype)
    loss = F.binary_cross_entropy_with_logits(
        chosen_logits, chosen_targets, pos_weight=weight, reduction="mean"
    )
    return loss, support


def joint_loss(outputs: dict[str, Tensor], batch: dict, config: LossConfig) -> dict[str, Tensor]:
    """Epitope and contact terms with their scored supports for logging."""
    epitope_loss, epitope_support = _masked_bce(
        outputs["epitope_logits"],
        batch["epitope_labels"],
        batch["epitope_mask"],
        config.epitope_pos_weight,
        config.max_pos_weight,
    )
    if config.contact_weight > 0.0:
        contact_loss, contact_support = _masked_bce(
            outputs["contact_logits"],
            batch["contact_labels"],
            batch["contact_mask"],
            config.contact_pos_weight,
            config.max_pos_weight,
        )
    else:
        contact_loss = outputs["contact_logits"].sum() * 0.0
        contact_support = torch.zeros((), device=contact_loss.device)

    total = config.epitope_weight * epitope_loss + config.contact_weight * contact_loss
    return {
        "loss": total,
        "epitope_loss": epitope_loss.detach(),
        "contact_loss": contact_loss.detach(),
        "epitope_support": epitope_support.detach(),
        "contact_support": contact_support.detach(),
    }
