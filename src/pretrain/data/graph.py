"""One chain's atomic graph as a validated, typed, framework-independent view.

``AtomicGraph.from_release`` is the only sanctioned way to turn a ``ReleaseReader``
payload into model input. It proves every array agreement the rest of the stage assumes,
so no downstream module re-checks shapes against the release schema.

Field names follow the *shipped* metadata, which differs from the design specification:
each residue carries ``one_letter`` and ``name``, not ``one_letter_code``.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pretrain.config import COVALENT_EDGE, SPATIAL_EDGE

#: Arrays every pdb_redo graph payload must provide, with their exact shipped dtypes.
REQUIRED_ARRAYS = {
    "positions": np.float32,
    "atomic_numbers": np.int16,
    "atom_names": np.str_,
    "atom_to_residue": np.int32,
    "formal_charge": np.int8,
    "aromatic": np.bool_,
    "experimental_b_factor": np.float32,
    "occupancy": np.float32,
    "edge_index": np.int32,
    "edge_type": np.int8,
    "bond_order": np.float32,
    "edge_distance": np.float32,
    "heavy_complete": np.bool_,
    "backbone_complete": np.bool_,
}

#: Tolerance when re-deriving ``edge_distance`` from ``positions``, in Angstrom.
DISTANCE_TOLERANCE = 1.0e-2


def _check_dtype(name: str, array: NDArray, expected: type) -> None:
    """Raise unless ``array`` has exactly the dtype the release schema promises."""
    if expected is np.str_:
        if array.dtype.kind != "U":
            raise ValueError(f"{name} must be a Unicode array, found {array.dtype}")
        return
    if array.dtype != np.dtype(expected):
        raise ValueError(f"{name} must have dtype {np.dtype(expected)}, found {array.dtype}")


@dataclass(frozen=True)
class AtomicGraph:
    """One resolved chain: heavy atoms, bonds, spatial neighbours and residue identity.

    Atom arrays have length ``n_atoms``; residue arrays have length ``n_residues``;
    edge arrays have length ``n_edges``. Positions are Angstrom in the release's
    centred export frame. Every instance returned by ``from_release`` has passed
    ``validate``.
    """

    chain_id: str
    positions: NDArray[np.float32]
    atomic_numbers: NDArray[np.int16]
    atom_names: NDArray[np.str_]
    atom_to_residue: NDArray[np.int32]
    formal_charge: NDArray[np.int8]
    aromatic: NDArray[np.bool_]
    edge_index: NDArray[np.int32]
    edge_type: NDArray[np.int8]
    bond_order: NDArray[np.float32]
    edge_distance: NDArray[np.float32]
    residue_one_letter: tuple[str, ...]
    residue_chain_id: tuple[str, ...]
    residue_sequence_index: NDArray[np.int32]
    heavy_complete: NDArray[np.bool_]
    backbone_complete: NDArray[np.bool_]

    @property
    def n_atoms(self) -> int:
        """Number of observed heavy atoms."""
        return int(self.positions.shape[0])

    @property
    def n_residues(self) -> int:
        """Number of resolved residues; the row count of the exported feature matrix."""
        return len(self.residue_one_letter)

    @property
    def n_edges(self) -> int:
        """Number of directed edges, covalent and spatial together."""
        return int(self.edge_index.shape[1])

    @classmethod
    def from_release(cls, chain_id: str, graph: dict, metadata: dict) -> "AtomicGraph":
        """Build a validated graph from one release graph NPZ and its metadata JSON.

        Input: the chain's manifest ``chain_id``, the dict returned by
        ``ReleaseReader.read_artifact`` for ``artifacts.graph``, and the dict for
        ``artifacts.metadata``. Output: a validated ``AtomicGraph`` whose residue rows
        are in the metadata's ``residues`` order. Raises ``ValueError`` on any missing
        key, dtype mismatch, shape disagreement or out-of-range index.
        """
        missing = sorted(set(REQUIRED_ARRAYS) - set(graph))
        if missing:
            raise ValueError(f"{chain_id}: graph payload is missing arrays {missing}")
        for name, expected in REQUIRED_ARRAYS.items():
            _check_dtype(f"{chain_id}: {name}", graph[name], expected)
        if "residues" not in metadata:
            raise ValueError(f"{chain_id}: metadata has no residues table")
        residues = metadata["residues"]
        if not residues:
            raise ValueError(f"{chain_id}: metadata residues table is empty")
        for field in ("one_letter", "chain_id", "sequence_index"):
            if any(field not in residue for residue in residues):
                raise ValueError(f"{chain_id}: metadata residues lack '{field}'")

        instance = cls(
            chain_id=chain_id,
            positions=graph["positions"],
            atomic_numbers=graph["atomic_numbers"],
            atom_names=graph["atom_names"],
            atom_to_residue=graph["atom_to_residue"],
            formal_charge=graph["formal_charge"],
            aromatic=graph["aromatic"],
            edge_index=graph["edge_index"],
            edge_type=graph["edge_type"],
            bond_order=graph["bond_order"],
            edge_distance=graph["edge_distance"],
            residue_one_letter=tuple(str(r["one_letter"]) for r in residues),
            residue_chain_id=tuple(str(r["chain_id"]) for r in residues),
            residue_sequence_index=np.asarray(
                [int(r["sequence_index"]) for r in residues], dtype=np.int32
            ),
            heavy_complete=graph["heavy_complete"],
            backbone_complete=graph["backbone_complete"],
        )
        instance.validate()
        return instance

    def validate(self) -> None:
        """Prove every agreement the pretraining stage relies on.

        Guarantees on return: all atom arrays share ``n_atoms``; all residue arrays share
        ``n_residues``; all edge arrays share ``n_edges``; positions are finite; every
        atom maps into the residue table; every residue owns at least one atom (so
        residue mean-pooling can never divide by zero); edge endpoints are in range;
        edge types are known; and ``edge_distance`` agrees with ``positions``.
        """
        n = self.n_atoms
        if self.positions.shape != (n, 3):
            raise ValueError(f"{self.chain_id}: positions must be [N, 3]")
        if n == 0:
            raise ValueError(f"{self.chain_id}: graph has no atoms")
        if not np.isfinite(self.positions).all():
            raise ValueError(f"{self.chain_id}: positions contain non-finite values")
        atom_fields = ("atomic_numbers", "atom_names", "atom_to_residue", "formal_charge")
        for name in (*atom_fields, "aromatic"):
            array = getattr(self, name)
            if array.shape != (n,):
                raise ValueError(f"{self.chain_id}: {name} must align with {n} atoms")
        if np.any(self.atomic_numbers <= 1):
            raise ValueError(f"{self.chain_id}: atomic_numbers must describe heavy atoms")

        r = self.n_residues
        if len(self.residue_chain_id) != r or self.residue_sequence_index.shape != (r,):
            raise ValueError(f"{self.chain_id}: residue identity arrays disagree")
        if self.heavy_complete.shape != (r,) or self.backbone_complete.shape != (r,):
            raise ValueError(f"{self.chain_id}: completeness arrays must align with {r} residues")
        if np.any(self.atom_to_residue < 0) or np.any(self.atom_to_residue >= r):
            raise ValueError(f"{self.chain_id}: atom_to_residue leaves the residue table")
        counts = np.bincount(self.atom_to_residue, minlength=r)
        if np.any(counts == 0):
            empty = int(np.flatnonzero(counts == 0)[0])
            raise ValueError(f"{self.chain_id}: residue {empty} owns no atom")

        e = self.n_edges
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError(f"{self.chain_id}: edge_index must be [2, E]")
        for name in ("edge_type", "bond_order", "edge_distance"):
            if getattr(self, name).shape != (e,):
                raise ValueError(f"{self.chain_id}: {name} must align with {e} edges")
        if e:
            if np.any(self.edge_index < 0) or np.any(self.edge_index >= n):
                raise ValueError(f"{self.chain_id}: edge endpoint outside the atom table")
            if not np.isin(self.edge_type, (COVALENT_EDGE, SPATIAL_EDGE)).all():
                raise ValueError(f"{self.chain_id}: unknown edge_type")
            if not np.isfinite(self.edge_distance).all():
                raise ValueError(f"{self.chain_id}: edge_distance contains non-finite values")
            derived = np.linalg.norm(
                self.positions[self.edge_index[0]] - self.positions[self.edge_index[1]], axis=1
            )
            worst = float(np.abs(derived - self.edge_distance).max())
            if worst > DISTANCE_TOLERANCE:
                raise ValueError(
                    f"{self.chain_id}: edge_distance disagrees with positions by {worst:.4f} A"
                )

    def residue_atom_counts(self) -> NDArray[np.int64]:
        """Return ``[R]`` atom counts per residue, every entry strictly positive."""
        return np.bincount(self.atom_to_residue, minlength=self.n_residues)
