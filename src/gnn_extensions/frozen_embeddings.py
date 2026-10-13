"""Frozen full-chain AsEP sequence features, independent of coordinates and labels.

The AsEP 1.2.0 release uses ESM2-35M's final (12th) layer for the
antigen and IgFold's ``bert_embs`` for the antibody. IgFold 0.4.0 defines
``bert_embs`` as the concatenation of independently embedded AntiBERTy
heavy/light chains, after removing their special tokens. Its structure
prediction weights are unnecessary for extracting these same features.

Optional dependencies: fair-esm==2.0.0, antiberty==0.1.3,
transformers==4.40.2 (plus its dependencies). These historical versions
are deliberate; a new package or checkpoint requires a new parity audit.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import torch


CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _sequence(sequence: str, partner: str, maximum: int | None = None) -> str:
    if not isinstance(sequence, str) or not sequence:
        raise ValueError(f"{partner} must be a nonempty full amino acid sequence")
    if set(sequence) - CANONICAL:
        raise ValueError(f"{partner} contains noncanonical amino acids; do not silently normalize or truncate")
    if maximum is not None and len(sequence) > maximum:
        raise ValueError(f"{partner} exceeds the model limit of {maximum} residues")
    return sequence


def select_full_sequence_nodes(embedding: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply a structure/CDR mapping only after full-chain sequence inference."""
    mask = torch.as_tensor(mask)
    if mask.dtype != torch.bool or mask.ndim != 1 or embedding.ndim != 2 or len(mask) != len(embedding):
        raise ValueError("A boolean one-dimensional mask must align with the full embedding")
    if not torch.isfinite(embedding).all():
        raise ValueError("Nonfinite sequence embedding")
    return embedding[mask.to(embedding.device)].detach().float().cpu().contiguous()


class AsepFrozenEmbedder:
    """CPU-capable exact-model feature extractor with per-chain memoization.

    Inputs must be the full sequences corresponding to the chosen mapping.
    Feeding only CDR or surface residues would lose sequence context and would
    not reproduce AsEP's features. No structure predictions, contacts or
    target labels are used by this class.
    """

    def __init__(self, device: str = "cpu"):
        try:
            import esm
            from antiberty import AntiBERTyRunner
        except ImportError as exc:
            raise ImportError("AsEP sequence inference requires optional fair-esm and legacy AntiBERTy dependencies; see this module's docstring") from exc
        self.device = torch.device(device)
        self.esm, self.alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        self.esm.to(self.device).eval().requires_grad_(False)
        self.batch_converter = self.alphabet.get_batch_converter()
        self.antiberty = AntiBERTyRunner()
        self.antiberty.device = self.device
        self.antiberty.model.to(self.device).eval().requires_grad_(False)
        self._cache: dict[tuple[str, str], torch.Tensor] = {}

    @torch.no_grad()
    def antigen(self, sequence: str) -> torch.Tensor:
        sequence = _sequence(sequence, "antigen")
        key = ("esm2_t12_35M_UR50D:layer12", sequence)
        if key not in self._cache:
            _, _, tokens = self.batch_converter([("antigen", sequence)])
            output = self.esm(tokens.to(self.device), repr_layers=[12], return_contacts=False)
            features = output["representations"][12][0, 1:len(sequence)+1]
            self._cache[key] = self._validate(features, len(sequence), 480)
        return self._cache[key].clone()

    @torch.no_grad()
    def antibody(self, heavy: str, light: str) -> torch.Tensor:
        heavy = _sequence(heavy, "heavy chain", 510)
        light = _sequence(light, "light chain", 510)
        missing = list(dict.fromkeys(s for s in (heavy, light) if ("antiberty_md_smooth:layer8", s) not in self._cache))
        if missing:
            # Batch independent chains as IgFold does; never concatenate their
            # raw sequence into a single transformer input.
            representations = self.antiberty.embed(missing, hidden_layer=-1, return_attention=False)
            for sequence, representation in zip(missing, representations, strict=True):
                self._cache[("antiberty_md_smooth:layer8", sequence)] = self._validate(representation[1:-1], len(sequence), 512)
        return torch.cat([self._cache[("antiberty_md_smooth:layer8", s)] for s in (heavy, light)], dim=0).clone()

    def full_features(self, heavy: str, light: str, antigen: str) -> dict[str, torch.Tensor]:
        return {"x_b_full": self.antibody(heavy, light), "x_g_full": self.antigen(antigen)}

    def masked_features(self, heavy: str, light: str, antigen: str,
                        antibody_cdr_mask: torch.Tensor, antigen_surface_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        full = self.full_features(heavy, light, antigen)
        return {"x_b": select_full_sequence_nodes(full["x_b_full"], antibody_cdr_mask),
                "x_g": select_full_sequence_nodes(full["x_g_full"], antigen_surface_mask)}

    @staticmethod
    def _validate(features: torch.Tensor, length: int, dimension: int) -> torch.Tensor:
        if features.shape != (length, dimension) or not torch.isfinite(features).all():
            raise ValueError(f"Unexpected pretrained output; expected {(length, dimension)}, got {tuple(features.shape)}")
        return features.detach().float().cpu().contiguous()

    def provenance(self) -> dict:
        import antiberty
        import importlib.metadata

        checkpoint = Path(antiberty.__file__).resolve().parent / "trained_models/AntiBERTy_md_smooth/pytorch_model.bin"
        esm_checkpoint = Path(torch.hub.get_dir()) / "checkpoints/esm2_t12_35M_UR50D.pt"
        return {
            "antigen": {"model": "esm2_t12_35M_UR50D", "layer": 12, "dimension": 480,
                        "special_tokens": "exclude BOS and EOS", "sequence_context": "full single antigen chain"},
            "antibody": {"model": "AntiBERTy_md_smooth", "layer": 8, "dimension": 512,
                         "special_tokens": "exclude CLS and SEP per chain", "sequence_context": "full H and L independently; concatenate H then L",
                         "igfold_equivalent_field": "bert_embs; no folding model or refinement required"},
            "packages": {name: importlib.metadata.version(name) for name in ("torch", "fair-esm", "antiberty", "transformers", "tokenizers")},
            "checkpoint_sha256": {"antigen": hashlib.sha256(esm_checkpoint.read_bytes()).hexdigest(),
                                  "antibody": hashlib.sha256(checkpoint.read_bytes()).hexdigest()},
            "device": str(self.device), "autograd": "no_grad; normal tensors remain usable by trainable downstream layers", "dropout": "disabled; eval mode", "truncation": "none",
        }
