"""The weighted total objective and its per-term record.

    L = lambda_1 L_A + lambda_2 L_B + lambda_vq L_vq

Objectives A and B are optimised jointly in one step, not in separate phases: A is the
cheap, collapse-resistant alignment scaffold and B carries the geometry and chemistry
signal that makes the atomic encoder surface-aware.

``LossRecord`` keeps every term separately so a run's logs show which part is learning
and which has stalled. A total that is finite while one term quietly diverges is the
failure this record exists to expose.
"""

from dataclasses import dataclass, field

import torch
from torch import Tensor

from pretrain.config import PretrainConfig


@dataclass(frozen=True)
class LossRecord:
    """Every term of one optimisation step, plus diagnostics."""

    total: Tensor
    contrastive: Tensor
    reconstruct: Tensor
    quantization: Tensor
    terms: dict[str, Tensor] = field(default_factory=dict)

    def detached(self) -> dict[str, float]:
        """Flatten to plain floats for logging, detaching from the graph."""
        values = {
            "total": self.total,
            "contrastive": self.contrastive,
            "reconstruct": self.reconstruct,
            "quantization": self.quantization,
            **self.terms,
        }
        return {name: float(value.detach()) for name, value in values.items()}

    def validate(self) -> None:
        """Reject a step whose loss is not finite, before it corrupts the weights."""
        for name, value in self.detached().items():
            if not torch.isfinite(torch.tensor(value)):
                raise ValueError(f"loss term '{name}' is not finite: {value}")


def total_loss(
    config: PretrainConfig,
    contrastive: Tensor,
    reconstruct: dict[str, Tensor],
    quantization: Tensor,
    diagnostics: dict[str, Tensor] | None = None,
) -> LossRecord:
    """Combine the three objectives under their configured weights.

    Input: the configuration, objective A's scalar, objective B's term dictionary (as
    returned by ``MaskedPatchDecoder.forward``), objective VQ's scalar, and optional
    diagnostics to carry into the record. Output: a validated ``LossRecord`` whose
    ``total`` is the quantity to backpropagate.
    """
    if "total" not in reconstruct:
        raise ValueError("reconstruct must provide a 'total' term")
    total = (
        config.lambda_contrastive * contrastive
        + config.lambda_reconstruct * reconstruct["total"]
        + config.lambda_vq * quantization
    )
    terms = {f"reconstruct_{name}": value for name, value in reconstruct.items()}
    terms.update(diagnostics or {})
    record = LossRecord(
        total=total,
        contrastive=contrastive,
        reconstruct=reconstruct["total"],
        quantization=quantization,
        terms=terms,
    )
    record.validate()
    return record
