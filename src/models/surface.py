"""The surface branch of the supervised model, and its gate against the atomic branch.

Pretraining trains two encoders and exports only the atomic one, so the 453,051-parameter
surface encoder it also learned has never been transferred. That matters because the
surface representation is the stronger one downstream: on the 48-complex pilot a
*randomly initialised* surface model scored 0.2828 macro AP against 0.2658 for the
pretrained atomic model.

The two branches are also complementary rather than redundant. Each wins on 24 of those
48 complexes, their residual correlation after removing per-complex difficulty is -0.582,
and an oracle that picked the better branch per complex would score 0.3101. A plain
average scores 0.2743, *below* either branch, so the combination has to be selective.
:class:`FusedResidueEncoder` therefore learns a per-residue gate rather than a fixed
weighting.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from pretrain.config import PretrainConfig
from pretrain.encoders.surface import SurfaceEncoder


@dataclass
class SurfaceInputs:
    """Exactly the fields :class:`SurfaceEncoder` reads, batched across examples.

    Point and patch tables are concatenated with offsets applied, in the same style as
    the supervised atom tables, so one forward pass covers the whole batch.
    """

    points: Tensor  # [P, 3]
    normals: Tensor  # [P, 3]
    curvature: Tensor  # [P]
    chemistry: Tensor  # [P, C]
    point_neighbors: Tensor  # [P, K] into the batched point table
    patch_centers: Tensor  # [M, 3]
    patch_members: Tensor  # [M, patch_size] into the batched point table
    patch_batch: Tensor  # [M] which example
    n_chains: int

    def to(self, device: torch.device | str) -> SurfaceInputs:
        moved = {
            name: value.to(device) if torch.is_tensor(value) else value
            for name, value in vars(self).items()
        }
        return SurfaceInputs(**moved)


class SurfaceResidueEncoder(nn.Module):
    """Pretrained surface patches, interpolated onto residues.

    The encoder is the pretraining stage's own, so ``state.pt``'s ``surface_encoder.*``
    weights load into it directly. Patch embeddings are carried to residues by inverse
    distance over each residue's nearest patch centres, which is the propagation step
    the SurfBind paper uses to return from patches to points.
    """

    def __init__(self, config: PretrainConfig, chemistry_channels: int, width: int):
        super().__init__()
        self.config = config
        self.encoder = SurfaceEncoder(config, chemistry_channels)
        self.project = nn.Linear(config.feature_dim, width)

    def load_pretrained(self, state: dict[str, Tensor]) -> int:
        """Load ``surface_encoder.*`` rows out of a full pretraining state.

        Returns the number of tensors loaded. Raises if the checkpoint carries none,
        because silently training from scratch is exactly the failure that made the
        first transfer experiment meaningless.
        """
        prefix = "surface_encoder."
        rows = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        if not rows:
            raise ValueError("checkpoint carries no surface_encoder weights")
        self.encoder.load_state_dict(rows, strict=True)
        return len(rows)

    def forward(self, surface: SurfaceInputs, near: Tensor, weight: Tensor) -> Tensor:
        """Input the batched surface, ``[R, K]`` patch indices and ``[R, K]`` weights.

        Output ``[R, width]``, one row per residue in the batch's residue order.
        """
        patches = self.encoder(surface)
        context = (patches[near] * weight.unsqueeze(-1)).sum(dim=1)
        return self.project(context)


class FusedResidueEncoder(nn.Module):
    """Atomic and surface residue features combined by a learned per-residue gate.

    ``gate`` reads both branches and the residue's exposure, and returns one weight per
    residue. Buried chemistry is what the atomic graph knows and the shape of the
    accessible boundary is what the surface knows, so exposure is the natural thing for
    the gate to key on.

    The gate's final layer starts at zero, so the model begins at an even blend of the
    two branches and any departure from it is learned rather than an accident of
    initialisation.
    """

    def __init__(self, atomic: nn.Module, surface: SurfaceResidueEncoder, width: int):
        super().__init__()
        self.atomic = atomic
        self.surface = surface
        self.gate = nn.Sequential(
            nn.Linear(2 * width + 1, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.norm = nn.LayerNorm(width)

    def forward(self, partner: dict[str, Tensor]) -> Tensor:
        atomic = self.atomic(partner)
        surface = self.surface(
            partner["surface"], partner["surface_near"], partner["surface_weight"]
        )
        exposure = partner["residue_exposure"].unsqueeze(1)
        alpha = torch.sigmoid(self.gate(torch.cat([atomic, surface, exposure], dim=1)))
        return self.norm(alpha * atomic + (1.0 - alpha) * surface)

    def gate_values(self, partner: dict[str, Tensor]) -> Tensor:
        """The per-residue weight given to the atomic branch, for diagnostics."""
        with torch.no_grad():
            atomic = self.atomic(partner)
            surface = self.surface(
                partner["surface"], partner["surface_near"], partner["surface_weight"]
            )
            exposure = partner["residue_exposure"].unsqueeze(1)
            return torch.sigmoid(self.gate(torch.cat([atomic, surface, exposure], dim=1)))
