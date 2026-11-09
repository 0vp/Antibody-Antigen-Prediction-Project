"""Pack variable-size chains into one flat batch with segment offsets.

No PyG. Every per-chain array is concatenated along its leading axis and every index
array is shifted by the running offset of the table it points into, so a batch is
indistinguishable from one large disconnected graph. The ``*_batch`` vectors record
which chain each row came from, which is what the contrastive objective needs to keep
negatives inside the batch and what pooling needs to stay per-chain.

Four index spaces are offset independently and must not be confused: atoms, residues,
surface points and patches.
"""

from collections import defaultdict
from dataclasses import dataclass, fields

import numpy as np
import torch
from numpy.typing import NDArray

from pretrain.data.reader import ChainSample


@dataclass(frozen=True)
class PretrainBatch:
    """A batch of chains flattened into shared tables.

    Sizes: ``A`` atoms, ``R`` residues, ``E`` directed edges, ``P`` surface points,
    ``M`` patches, ``T`` patch-atom memberships and ``G`` chains, summed over the batch.
    """

    # -- atoms ----------------------------------------------------------------------
    positions: torch.Tensor  # [A, 3] float32
    atomic_numbers: torch.Tensor  # [A] int64
    formal_charge: torch.Tensor  # [A] float32
    aromatic: torch.Tensor  # [A] float32
    atom_to_residue: torch.Tensor  # [A] int64, into the batched residue table
    atom_batch: torch.Tensor  # [A] int64, which chain
    # -- edges ----------------------------------------------------------------------
    edge_index: torch.Tensor  # [2, E] int64, into the batched atom table
    edge_type: torch.Tensor  # [E] int64
    bond_order: torch.Tensor  # [E] float32
    edge_distance: torch.Tensor  # [E] float32
    # -- residues -------------------------------------------------------------------
    residue_batch: torch.Tensor  # [R] int64
    # -- surface --------------------------------------------------------------------
    points: torch.Tensor  # [P, 3] float32
    normals: torch.Tensor  # [P, 3] float32
    curvature: torch.Tensor  # [P] float32
    chemistry: torch.Tensor  # [P, C] float32
    point_to_atom: torch.Tensor  # [P] int64, into the batched atom table
    point_neighbors: torch.Tensor  # [P, K] int64, into the batched point table
    point_batch: torch.Tensor  # [P] int64
    # -- patches --------------------------------------------------------------------
    patch_centers: torch.Tensor  # [M, 3] float32
    patch_members: torch.Tensor  # [M, Kp] int64, into the batched point table
    patch_batch: torch.Tensor  # [M] int64
    # -- patch-to-atom correspondence -------------------------------------------------
    region_patch: torch.Tensor  # [T] int64, into the batched patch table
    region_atom: torch.Tensor  # [T] int64, into the batched atom table
    region_counts: torch.Tensor  # [M] int64
    # -- bookkeeping ------------------------------------------------------------------
    chain_ids: tuple[str, ...]
    n_atoms: torch.Tensor  # [G] int64
    n_residues: torch.Tensor  # [G] int64
    n_patches: torch.Tensor  # [G] int64

    @property
    def n_chains(self) -> int:
        """Number of chains packed into this batch."""
        return len(self.chain_ids)

    @property
    def total_atoms(self) -> int:
        """Rows in the batched atom table."""
        return int(self.positions.shape[0])

    @property
    def total_residues(self) -> int:
        """Rows in the batched residue table."""
        return int(self.residue_batch.shape[0])

    @property
    def total_patches(self) -> int:
        """Rows in the batched patch table."""
        return int(self.patch_batch.shape[0])

    def to(self, device: torch.device | str) -> "PretrainBatch":
        """Move every tensor to ``device``, leaving the identifiers untouched."""
        moved = {}
        for field in fields(self):
            value = getattr(self, field.name)
            moved[field.name] = value.to(device) if torch.is_tensor(value) else value
        return PretrainBatch(**moved)

    def validate(self) -> None:
        """Prove every index stays inside the table it addresses.

        Called at the top of the model's forward, so a malformed batch fails where it
        was built rather than inside an autograd kernel.
        """
        atoms, residues = self.total_atoms, self.total_residues
        points, patches = int(self.points.shape[0]), self.total_patches
        if atoms == 0 or residues == 0 or points == 0 or patches == 0:
            raise ValueError("batch has an empty atom, residue, point or patch table")
        checks = (
            ("atom_to_residue", self.atom_to_residue, residues),
            ("edge_index", self.edge_index, atoms),
            ("point_to_atom", self.point_to_atom, atoms),
            ("patch_members", self.patch_members, points),
            ("point_neighbors", self.point_neighbors, points),
            ("region_patch", self.region_patch, patches),
            ("region_atom", self.region_atom, atoms),
        )
        for name, tensor, limit in checks:
            if tensor.numel() and (int(tensor.min()) < 0 or int(tensor.max()) >= limit):
                raise ValueError(f"{name} leaves its table of size {limit}")
        if int(self.region_counts.sum()) != int(self.region_patch.numel()):
            raise ValueError("region_counts must sum to the number of memberships")
        for name, tensor, length in (
            ("atom_batch", self.atom_batch, atoms),
            ("residue_batch", self.residue_batch, residues),
            ("point_batch", self.point_batch, points),
            ("patch_batch", self.patch_batch, patches),
        ):
            if tensor.shape != (length,):
                raise ValueError(f"{name} must have one entry per row")
            if tensor.numel() and int(tensor.max()) >= self.n_chains:
                raise ValueError(f"{name} names a chain outside the batch")
        if not torch.isfinite(self.positions).all():
            raise ValueError("positions contain non-finite values")


def segment_mean(
    values: torch.Tensor, index: torch.Tensor, segments: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Average rows of ``values`` within each segment named by ``index``.

    Input: ``[T, D]`` values, ``[T]`` segment ids in ``[0, segments)``. Output:
    ``([segments, D], [segments])`` means and counts. An empty segment yields an
    all-zero row and a count of zero, so the caller can mask it instead of dividing by
    zero; no segment is silently given a fabricated value.
    """
    if values.ndim != 2:
        raise ValueError("segment_mean expects [T, D] values")
    if index.shape != (values.shape[0],):
        raise ValueError("index must have one entry per row of values")
    totals = values.new_zeros((segments, values.shape[1]))
    counts = values.new_zeros(segments)
    totals.index_add_(0, index, values)
    counts.index_add_(0, index, values.new_ones(values.shape[0]))
    return totals / counts.clamp(min=1.0).unsqueeze(1), counts


def to_padded(
    values: torch.Tensor, batch_index: torch.Tensor, n_chains: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter flat per-chain rows into a dense ``[G, L, D]`` tensor.

    Input: ``[T, D]`` rows and ``[T]`` chain ids, assumed grouped by chain in ascending
    order as ``collate`` produces them. Output: ``(padded, mask)`` where ``mask`` is
    ``[G, L]`` and true exactly at real rows. Padded positions are zero.

    Attention over the padded form costs ``G * L^2`` instead of the ``(sum L)^2`` of a
    flat block-diagonal mask, which is what keeps batches of long chains affordable.
    """
    if values.ndim != 2:
        raise ValueError("to_padded expects [T, D] values")
    counts = torch.bincount(batch_index, minlength=n_chains)
    longest = int(counts.max()) if counts.numel() else 0
    if longest == 0:
        raise ValueError("every chain in the batch is empty")
    mask = torch.arange(longest, device=values.device)[None, :] < counts[:, None]
    padded = values.new_zeros((n_chains, longest, values.shape[1]))
    padded[mask] = values
    return padded, mask


def from_padded(padded: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Gather a dense ``[G, L, D]`` tensor back into the flat ``[T, D]`` row order."""
    if padded.ndim != 3 or mask.shape != padded.shape[:2]:
        raise ValueError("from_padded expects [G, L, D] values and a [G, L] mask")
    return padded[mask]


def _cat(arrays: list[NDArray], dtype: torch.dtype) -> torch.Tensor:
    """Concatenate numpy arrays into one torch tensor of the requested dtype."""
    if not arrays:
        raise ValueError("cannot concatenate an empty list")
    return torch.as_tensor(np.concatenate(arrays, axis=0), dtype=dtype)


def collate(samples: list[ChainSample]) -> PretrainBatch:
    """Flatten chains into one batch, shifting each index space by its own offset.

    Input: one or more validated ``ChainSample``. Output: a validated ``PretrainBatch``.
    Guarantees: concatenation order matches the input order, and every index array
    addresses the batched table rather than its chain-local one.
    """
    if not samples:
        raise ValueError("cannot collate an empty batch")
    widths = {sample.chemistry.shape[1] for sample in samples}
    if len(widths) != 1:
        raise ValueError(f"chains disagree on the chemistry width: {sorted(widths)}")
    sizes = {sample.patches.patch_size for sample in samples}
    if len(sizes) != 1:
        raise ValueError(f"chains disagree on patch_size: {sorted(sizes)}")
    widths = {sample.point_neighbors.shape[1] for sample in samples}
    if len(widths) != 1:
        raise ValueError(f"chains disagree on point_neighbors: {sorted(widths)}")

    # A defaultdict rather than a fixed key list: a hand-maintained list of names
    # silently drifts out of step with the fields appended below.
    parts: defaultdict[str, list] = defaultdict(list)
    atom_offset = residue_offset = point_offset = patch_offset = 0
    for index, sample in enumerate(samples):
        graph, surface, patches = sample.graph, sample.surface, sample.patches
        parts["positions"].append(graph.positions)
        parts["atomic_numbers"].append(graph.atomic_numbers)
        parts["formal_charge"].append(graph.formal_charge)
        parts["aromatic"].append(graph.aromatic)
        parts["atom_to_residue"].append(graph.atom_to_residue.astype(np.int64) + residue_offset)
        parts["atom_batch"].append(np.full(graph.n_atoms, index, dtype=np.int64))

        parts["edge_index"].append(graph.edge_index.astype(np.int64) + atom_offset)
        parts["edge_type"].append(graph.edge_type)
        parts["bond_order"].append(graph.bond_order)
        parts["edge_distance"].append(graph.edge_distance)

        parts["residue_batch"].append(np.full(graph.n_residues, index, dtype=np.int64))

        parts["points"].append(surface.points)
        parts["normals"].append(surface.normals)
        parts["curvature"].append(surface.curvature)
        parts["chemistry"].append(sample.chemistry)
        parts["point_to_atom"].append(surface.point_to_atom.astype(np.int64) + atom_offset)
        parts["point_neighbors"].append(sample.point_neighbors.astype(np.int64) + point_offset)
        parts["point_batch"].append(np.full(surface.n_points, index, dtype=np.int64))

        parts["patch_centers"].append(patches.centers)
        parts["patch_members"].append(patches.member_index.astype(np.int64) + point_offset)
        parts["patch_batch"].append(np.full(patches.n_patches, index, dtype=np.int64))

        parts["region_patch"].append(
            sample.correspondence.patch_index.astype(np.int64) + patch_offset
        )
        parts["region_atom"].append(sample.correspondence.atom_index.astype(np.int64) + atom_offset)
        parts["region_counts"].append(sample.correspondence.counts.astype(np.int64))

        atom_offset += graph.n_atoms
        residue_offset += graph.n_residues
        point_offset += surface.n_points
        patch_offset += patches.n_patches

    batch = PretrainBatch(
        positions=_cat(parts["positions"], torch.float32),
        atomic_numbers=_cat(parts["atomic_numbers"], torch.int64),
        formal_charge=_cat(parts["formal_charge"], torch.float32),
        aromatic=_cat(parts["aromatic"], torch.float32),
        atom_to_residue=_cat(parts["atom_to_residue"], torch.int64),
        atom_batch=_cat(parts["atom_batch"], torch.int64),
        edge_index=torch.as_tensor(np.concatenate(parts["edge_index"], axis=1), dtype=torch.int64),
        edge_type=_cat(parts["edge_type"], torch.int64),
        bond_order=_cat(parts["bond_order"], torch.float32),
        edge_distance=_cat(parts["edge_distance"], torch.float32),
        residue_batch=_cat(parts["residue_batch"], torch.int64),
        points=_cat(parts["points"], torch.float32),
        normals=_cat(parts["normals"], torch.float32),
        curvature=_cat(parts["curvature"], torch.float32),
        chemistry=_cat(parts["chemistry"], torch.float32),
        point_to_atom=_cat(parts["point_to_atom"], torch.int64),
        point_neighbors=torch.as_tensor(
            np.concatenate(parts["point_neighbors"], axis=0), dtype=torch.int64
        ),
        point_batch=_cat(parts["point_batch"], torch.int64),
        patch_centers=_cat(parts["patch_centers"], torch.float32),
        patch_members=torch.as_tensor(
            np.concatenate(parts["patch_members"], axis=0), dtype=torch.int64
        ),
        patch_batch=_cat(parts["patch_batch"], torch.int64),
        region_patch=_cat(parts["region_patch"], torch.int64),
        region_atom=_cat(parts["region_atom"], torch.int64),
        region_counts=_cat(parts["region_counts"], torch.int64),
        chain_ids=tuple(sample.chain_id for sample in samples),
        n_atoms=torch.tensor([s.graph.n_atoms for s in samples], dtype=torch.int64),
        n_residues=torch.tensor([s.graph.n_residues for s in samples], dtype=torch.int64),
        n_patches=torch.tensor([s.patches.n_patches for s in samples], dtype=torch.int64),
    )
    batch.validate()
    return batch
