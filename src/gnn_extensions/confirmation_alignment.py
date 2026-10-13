"""Label-free ordered antigen-node receipts for immutable feature adapters."""
from __future__ import annotations

import hashlib
import json

import torch

AA = "ACDEFGHIKLMNPQRSTVWY"


def alignment_from_sequence(sequence, positions):
    if not isinstance(sequence, str) or not sequence or any(letter not in AA for letter in sequence):
        raise ValueError("Canonical nonempty selected antigen sequence required")
    values = positions.tolist() if isinstance(positions, torch.Tensor) else list(positions)
    if (len(values) != len(sequence) or any(type(value) is not int or value < 0 for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("Unique aligned nonnegative full-sequence positions required")
    return dict(node_sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
                seqpos_sha256=hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest(),
                nodes=len(values))


def node_alignment(sample):
    """Read only AA20 and ordered full-sequence indices; no labels/predictions."""
    onehot, positions = sample["onehot_g"], sample["seqpos_g"]
    if (onehot.ndim != 2 or onehot.shape[1] != 20 or not len(onehot)
            or not torch.all((onehot == 0) | (onehot == 1)) or not torch.all(onehot.sum(1) == 1)):
        raise ValueError("Exactly one canonical AA20 identity per antigen node required")
    if positions.dtype != torch.long or positions.shape != (len(onehot),):
        raise ValueError("Aligned long seqpos_g required")
    sequence = "".join(AA[index] for index in onehot.argmax(1).tolist())
    return alignment_from_sequence(sequence, positions)
