"""Framework-independent interfaces shared by preprocessing and model code.

Arrays use zero-based indices. Protein graphs never contain partner-contact edges.
These minimal typed views cover geometry and mappings. The complete NPZ/JSON wire
format, chemistry features and uncertainty annotations are documented in the release
SCHEMA.md and returned as dictionaries by data.packaging.reader.ReleaseReader.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ResidueKey:
    """Stable identity; label_seq_id is mmCIF's 1-based polymer sequence position."""

    chain_id: str  # mmCIF label_asym_id, not auth_asym_id
    label_seq_id: int
    auth_seq_id: str
    insertion_code: str
    residue_name: str


@dataclass(frozen=True)
class ProteinGraph:
    """One partner's resolved heavy atoms, independently usable by any encoder."""

    positions: NDArray[np.float32]  # [N, 3], Angstrom
    atomic_numbers: NDArray[np.int16]  # [N]
    edge_index: NDArray[np.int32]  # [2, E], directed, both directions
    edge_type: NDArray[np.int8]  # [E], 0=covalent, 1=nonbonded spatial
    atom_to_residue: NDArray[np.int32]  # [N], indexes residues below
    residues: tuple[ResidueKey, ...]  # R resolved residues, deterministic chain/sequence order

    def validate(self) -> None:
        """Reject malformed or misaligned graph tensors before model integration."""
        n = len(self.atomic_numbers)
        if self.positions.shape != (n, 3) or not np.isfinite(self.positions).all():
            raise ValueError("positions must be finite [N, 3]")
        if self.atomic_numbers.shape != (n,) or np.any(self.atomic_numbers <= 1):
            raise ValueError("atomic_numbers must describe heavy atoms")
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        if self.edge_type.shape != (self.edge_index.shape[1],):
            raise ValueError("edge_type must align with edges")
        if not np.isin(self.edge_type, [0, 1]).all():
            raise ValueError("unknown edge type")
        if np.any(self.edge_index < 0) or np.any(self.edge_index >= n):
            raise ValueError("edge endpoint outside protein")
        if self.atom_to_residue.shape != (n,):
            raise ValueError("atom_to_residue must align with atoms")
        if np.any(self.atom_to_residue < 0) or np.any(self.atom_to_residue >= len(self.residues)):
            raise ValueError("atom_to_residue outside residue table")


@dataclass(frozen=True)
class ComplexExample:
    """Model inputs and experimental labels kept in distinct fields.

    Contact rows index antibody residues, columns index antigen residues. Only
    resolved residues are represented; missing sequence positions are not negatives.
    """

    example_id: str
    split: Literal["train", "validation", "test"]
    antibody: ProteinGraph
    antigen: ProteinGraph
    contact_pairs: NDArray[np.int32]  # [2, K], sparse positive residue pairs
    epitope_labels: NDArray[np.bool_]  # [R_ag]
