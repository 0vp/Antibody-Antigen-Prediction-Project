"""End-to-end prediction propagation over an independently built residue graph.

The same surface network predicts residue logits. Personalized propagation then
lets nearby residues exchange prediction evidence while retaining each node's
own signal. This APPNP-inspired, row-stochastic variant has no extra parameters.
"""
from __future__ import annotations

from torch import nn

from .asep_surface_models import SurfSurfaceModel
from .asep_surface_batch import forward_surface_batch
from .graph_propagation import propagate


VARIANTS = ("baseline", "propagate", "shuffled")


class PropagationSurfaceModel(nn.Module):
    def __init__(self, encoder_class, variant="propagate", dim=64, restart=.5, steps=10, distance_scale=1.e6):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown propagation variant: {variant}")
        self.variant, self.restart, self.steps, self.distance_scale = variant, restart, steps, distance_scale
        self.base = SurfSurfaceModel(encoder_class, "baseline", dim=dim)

    def forward(self, sample):
        return self.forward_batch([sample])[0]

    def forward_batch(self, samples):
        outputs = forward_surface_batch(self.base, samples)
        if self.variant != "baseline":
            for sample, output in zip(samples, outputs):
                edge = sample["edge_index_g"]
                if self.variant == "shuffled":
                    # Cached deterministic node permutation preserves topology
                    # and degree sequence while destroying residue association.
                    edge = sample["propagation_permutation"][edge]
                probability = output["node"].sigmoid()
                prediction = propagate(probability, edge, sample["node_pos_g"],
                                       self.restart, self.steps, self.distance_scale)
                output["node"] = prediction.clamp(1.e-6, 1-1.e-6).logit()
        return outputs
