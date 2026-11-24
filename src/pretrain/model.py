"""The dual-encoder pretrainer: one forward pass, three jointly optimised objectives.

Only ``atomic_encoder`` and ``export_head`` survive pretraining. The surface encoder,
the quantiser and the decoder exist to manufacture a learning signal and are discarded
by ``pretrain.export``.

Forward pass:

1. encode atoms, and pool them per patch atomic region;
2. encode the surface into per-patch embeddings;
3. quantise the patch embeddings into discrete codes;
4. align patches with their atomic regions (objective A);
5. hide a fraction of patches and rebuild them from their atoms (objective B);
6. combine under the configured weights.
"""

import torch
from torch import Tensor, nn

from pretrain.config import PretrainConfig
from pretrain.data.collate import PretrainBatch
from pretrain.encoders.atomic import AtomicEncoder
from pretrain.encoders.surface import SurfaceEncoder
from pretrain.objectives.contrastive import alignment_accuracy, info_nce
from pretrain.objectives.losses import LossRecord, total_loss
from pretrain.objectives.masking import mask_patches
from pretrain.objectives.reconstruct import MaskedPatchDecoder
from pretrain.objectives.vq import VectorQuantizer


class DualEncoderPretrainer(nn.Module):
    """Atomic encoder plus the scaffold that teaches it the surface.

    New runs export mean-pooled atomic features directly. The optional legacy
    projection preserves the feature contract of older checkpoints.
    """

    def __init__(self, config: PretrainConfig, chemistry_channels: int):
        super().__init__()
        self.config = config
        self.chemistry_channels = chemistry_channels
        self.atomic_encoder = AtomicEncoder(config)
        self.surface_encoder = SurfaceEncoder(config, chemistry_channels)
        self.quantizer = VectorQuantizer(config)
        self.decoder = MaskedPatchDecoder(config, chemistry_channels)
        self.export_head = nn.Identity()
        if config.export_projection == "linear_norm":
            self.export_head = nn.Sequential(
                nn.Linear(config.feature_dim, config.feature_dim),
                nn.LayerNorm(config.feature_dim),
            )

    def residue_features(self, batch: PretrainBatch) -> Tensor:
        """The deliverable: ``[R, feature_dim]`` rows, one per residue, in batch order.

        This is the only path ``pretrain.export`` uses, so training and export run
        exactly the same code.
        """
        atoms = self.atomic_encoder(batch)
        return self.export_head(AtomicEncoder.pool_residues(atoms, batch))

    def forward(self, batch: PretrainBatch, generator: torch.Generator) -> LossRecord:
        """Run one full pretraining step's forward pass.

        Input: a validated batch and a seeded generator driving the patch mask. Output:
        a ``LossRecord`` whose ``total`` is ready to backpropagate.

        Raises ``ValueError`` if the batch holds too few usable patches for the
        objectives to be defined, rather than returning a degenerate zero loss.
        """
        batch.validate()
        if batch.chemistry.shape[1] != self.chemistry_channels:
            raise ValueError(
                f"batch has {batch.chemistry.shape[1]} chemistry channels, "
                f"model expects {self.chemistry_channels}"
            )

        atom_features = self.atomic_encoder(batch)
        region_features, region_valid = AtomicEncoder.pool_regions(atom_features, batch)

        mask = mask_patches(batch.patch_batch, batch.n_chains, self.config.mask_ratio, generator)
        # A hidden patch with no atoms beneath it would have to be rebuilt from a zero
        # vector, so it is kept visible instead of supervising noise.
        masked = mask.masked & region_valid
        if not bool(masked.any()):
            raise ValueError("no masked patch has a non-empty atomic region")

        # The point convolution and patch pooling are masking-independent, so they run
        # once and feed both contextualisations.
        pooled = self.surface_encoder.pool_patches(self.surface_encoder.encode_points(batch), batch)
        # The distance bias is the largest tensor in the forward pass, so it is built
        # once and shared by both contextualisations.
        geometry = self.surface_encoder.patch_geometry(batch)
        patch_features = self.surface_encoder.contextualize(pooled, batch, geometry=geometry)

        quantized = self.quantizer(patch_features)
        contrastive = info_nce(
            patch_features, region_features, self.config.temperature, region_valid
        )

        # Objective A and the code targets describe each patch itself, so they read the
        # unrestricted encoding. The decoder's visible context is what must not have
        # seen the patches it is asked to rebuild.
        context = patch_features
        if self.config.mask_before_context:
            context = self.surface_encoder.contextualize(
                pooled, batch, visible=~masked, geometry=geometry
            )
        reconstruct = self.decoder(context, region_features, quantized.indices, masked, batch)

        valid_count = region_valid.sum().float()
        code_counts = torch.bincount(quantized.indices, minlength=self.config.codebook_size)
        diagnostics = {
            "active_codes": (code_counts > 0).sum().float(),
            "dominant_code_fraction": code_counts.max().float() / code_counts.sum(),
            "alignment_chance": valid_count.reciprocal(),
            "contrastive_chance": valid_count.log(),
            "valid_patches": valid_count,
            "codebook_utilization": quantized.perplexity / self.config.codebook_size,
            "vq_perplexity": quantized.perplexity,
            "alignment_accuracy": alignment_accuracy(patch_features, region_features, region_valid),
            "masked_patches": torch.tensor(float(int(masked.sum())), device=masked.device),
            "empty_regions": torch.tensor(float(int((~region_valid).sum())), device=masked.device),
        }
        return total_loss(self.config, contrastive, reconstruct, quantized.loss, diagnostics)

    def export_state(self) -> dict[str, Tensor]:
        """The subset of weights export needs: the atomic encoder and its head.

        Keeping this explicit is what makes the handoff auditable: the checkpoint that
        the downstream model consumes provably contains no surface scaffold.
        """
        keep = ("atomic_encoder.", "export_head.")
        return {name: value for name, value in self.state_dict().items() if name.startswith(keep)}
