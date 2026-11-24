"""Vector quantisation of patch latents into discrete surface codes.

Each patch latent is projected to ``code_dim`` and snapped to its nearest codebook
vector. The resulting index is objective B's classification target; the straight-through
estimator lets gradients reach the surface encoder despite the hard assignment.

    kappa*_m = argmin_kappa || z_m - e_kappa ||_2
    L_vq     = mean_m ( || sg[z_m] - e_{kappa*} ||^2 + beta || z_m - sg[e_{kappa*}] ||^2 )

The first term pulls the chosen code toward the latent and the second commits the
latent to its code; ``sg`` is the stop-gradient.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from pretrain.config import PretrainConfig


@dataclass(frozen=True)
class Quantized:
    """Result of quantising a batch of latents."""

    latents: Tensor  # [M, d_c] the projected, pre-quantisation latents
    quantized: Tensor  # [M, d_c] straight-through codes, safe to backpropagate through
    indices: Tensor  # [M] int64 chosen codebook rows: objective B's targets
    loss: Tensor  # scalar commitment + codebook loss
    perplexity: Tensor  # scalar effective number of codes in use


class VectorQuantizer(nn.Module):
    """Snap latents to a learned codebook with a straight-through estimator.

    ``perplexity`` is reported so codebook collapse is visible in the logs rather than
    silently degrading objective B into a constant-target problem. It is a diagnostic,
    never repaired behind the caller's back.
    """

    def __init__(self, config: PretrainConfig):
        super().__init__()
        self.config = config
        self.projection = nn.Linear(config.feature_dim, config.code_dim)
        self.codebook = nn.Embedding(config.codebook_size, config.code_dim)
        # The usual VQ-VAE initialisation: uniform over 1/K, so no code starts dominant.
        bound = 1.0 / config.codebook_size
        nn.init.uniform_(self.codebook.weight, -bound, bound)

    def assign(self, latents: Tensor) -> Tensor:
        """Nearest codebook row for each latent.

        Input ``[M, d_c]``; output ``[M]`` int64. Uses the expansion
        ``||z - e||^2 = ||z||^2 - 2 z.e + ||e||^2``, which avoids materialising the
        ``[M, K, d_c]`` difference tensor.
        """
        if latents.ndim != 2 or latents.shape[1] != self.config.code_dim:
            raise ValueError(f"latents must be [M, {self.config.code_dim}]")
        codes = self.codebook.weight
        distances = (
            latents.pow(2).sum(1, keepdim=True)
            - 2.0 * latents @ codes.t()
            + codes.pow(2).sum(1)[None, :]
        )
        return distances.argmin(dim=1)

    def code_logits(self, latents: Tensor) -> Tensor:
        """Unnormalised log-probabilities over the codebook, ``[M, K]``.

        Negative squared distance, so the nearest code is the most probable one and the
        relaxed posterior agrees with the hard assignment in the zero-temperature limit.
        """
        codes = self.codebook.weight
        distances = (
            latents.pow(2).sum(1, keepdim=True)
            - 2.0 * latents @ codes.t()
            + codes.pow(2).sum(1)[None, :]
        )
        return -distances

    def relaxed(self, patch_features: Tensor) -> Quantized:
        """The paper's formulation: a relaxed posterior with a KL to a uniform prior.

        SurfBind follows the discrete-VAE paradigm, sampling a masked patch's latent
        code through a Gumbel-Softmax relaxation and regularising the posterior toward a
        uniform prior over the codebook. That KL is what makes collapse costly: it is
        ``log K`` minus the entropy of the assignment distribution, so a model that
        routes every patch to a handful of codes pays for it directly.

        Our other formulation - hard nearest-neighbour assignment with a commitment
        loss - has no such term, and on run ``full-11710024`` the codebook duly
        collapsed to 28 of 1,024 codes.
        """
        latents = self.projection(patch_features)
        logits = self.code_logits(latents) / self.config.gumbel_temperature
        probabilities = torch.softmax(logits, dim=1)
        # KL(q || uniform) = log K - H(q); minimising it spreads the posterior.
        entropy = -(probabilities * torch.log(probabilities.clamp(min=1.0e-12))).sum(1)
        divergence = math.log(self.config.codebook_size) - entropy.mean()
        weights = nn.functional.gumbel_softmax(
            logits, tau=self.config.gumbel_temperature, hard=not self.training
        )
        quantized = weights @ self.codebook.weight
        indices = logits.argmax(dim=1)
        return Quantized(
            latents=latents,
            quantized=quantized,
            indices=indices,
            loss=divergence,
            perplexity=self._perplexity(indices),
        )

    def forward(self, patch_features: Tensor) -> Quantized:
        """Project, quantise and score a batch of patch embeddings.

        Input ``[M, feature_dim]``. Output a ``Quantized`` whose ``quantized`` field
        equals the codebook vectors in value but carries the latents' gradient, so the
        decoder trains the encoder through the hard assignment.
        """
        if patch_features.ndim != 2:
            raise ValueError("patch_features must be [M, feature_dim]")
        if patch_features.shape[0] == 0:
            raise ValueError("cannot quantise an empty batch of patches")
        if self.config.vq_mode == "relaxed":
            return self.relaxed(patch_features)
        latents = self.projection(patch_features)
        indices = self.assign(latents)
        codes = self.codebook(indices)

        codebook_term = (codes - latents.detach()).pow(2).sum(dim=1).mean()
        commitment_term = (latents - codes.detach()).pow(2).sum(dim=1).mean()
        loss = codebook_term + self.config.commitment * commitment_term

        quantized = latents + (codes - latents).detach()
        return Quantized(
            latents=latents,
            quantized=quantized,
            indices=indices,
            loss=loss,
            perplexity=self._perplexity(indices),
        )

    def _perplexity(self, indices: Tensor) -> Tensor:
        """Effective number of codes in use: ``exp(H)`` of the assignment histogram."""
        counts = torch.bincount(indices, minlength=self.config.codebook_size).float()
        probabilities = counts / counts.sum()
        entropy = -(probabilities * torch.log(probabilities.clamp(min=1.0e-12))).sum()
        return torch.exp(entropy)
