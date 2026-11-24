"""Torch dataset and batching over the published release.

One :class:`~data.packaging.reader.ReleaseReader` is created per loader worker,
as the release documentation requires. Canonical validation and test rows stay
fixed; training-only augmented views are opt-in and sampled with parent-aware
weights so parents with more accepted views do not dominate.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from data.packaging.reader import ReleaseReader
from evaluation.rsa import surface_mask
from models import features as feat
from models.surface import SurfaceInputs

# Validation rows whose source deposition also appears in training. The primary
# split keeps them; the PDB-disjoint sensitivity analysis excludes them.
SHARED_DEPOSITION_VALIDATION = ("pdb_00006itc_V_+", "pdb_00008ya0_V_+")


def read_jsonl(path: Path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


@dataclass(frozen=True)
class DataConfig:
    root: Path
    split: str
    # "observed" scores every represented resolved residue; "strict" only scores
    # negatives where completeness makes a negative meaningful.
    label_policy: str = "observed"
    use_augmentation: bool = False
    use_plm: bool = True
    use_cdr: bool = True
    pdb_disjoint_validation: bool = False
    limit: int | None = None
    cohort: str | None = None
    # Directory of pretraining-style partner surfaces keyed by graph SHA-256, built by
    # scripts/benchmark/prepare_supervised_surfaces.py. Only the fusion model needs it.
    surface_cache: Path | None = None
    # Patch centres each residue interpolates from, as in the paper's propagation step.
    surface_neighbours: int = 3
    # Score only antigen residues at or above this relative solvent accessibility, the
    # filter the SurfBind paper evaluates under. None scores every represented residue,
    # which is this project's own default and a different population from theirs.
    rsa_threshold: float | None = None


class ReleaseDataset(Dataset):
    """Supervised antibody-antigen examples as model-ready NumPy blocks."""

    def __init__(self, config: DataConfig):
        self.config = config
        root = Path(config.root)
        self.root = root
        if config.label_policy not in {"observed", "strict"}:
            raise ValueError("label_policy must be 'observed' or 'strict'")

        records = [
            record
            for record in read_jsonl(root / "manifests" / "examples.jsonl")
            if record["split"] == config.split
        ]
        if config.split == "validation" and config.pdb_disjoint_validation:
            records = [r for r in records if r["example_id"] not in SHARED_DEPOSITION_VALIDATION]
        if config.use_augmentation and config.split == "train":
            augmented = root / "manifests" / "augmentations.jsonl"
            if augmented.exists():
                records += [r for r in read_jsonl(augmented) if r["status"] == "complete"]
        if config.cohort:
            ids = json.loads(Path(config.cohort).read_text())["ids"][config.split]
            allowed = set(ids)
            records = [r for r in records if r["example_id"] in allowed]
            if len(ids) != len(allowed) or {r["example_id"] for r in records} != allowed:
                raise ValueError(f"cohort does not match release split {config.split}")
        records.sort(key=lambda record: record["example_id"])
        if config.limit:
            records = records[: config.limit]
        self.records = records

        self.embeddings: dict[str, dict] = {}
        index = root / "shared" / "embeddings" / "index.jsonl"
        if config.use_plm:
            if not index.exists():
                raise FileNotFoundError(f"missing embedding index: {index}")
            self.embeddings = {row["sequence_id"]: row for row in read_jsonl(index)}

        self._reader: ReleaseReader | None = None
        self._embedding_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self.records)

    @property
    def reader(self) -> ReleaseReader:
        if self._reader is None:
            self._reader = ReleaseReader(self.root)
        return self._reader

    def sampling_weights(self) -> np.ndarray:
        """One over the number of views sharing a parent, for balanced sampling."""
        parents = [record.get("parent_id", record["example_id"]) for record in self.records]
        counts: dict[str, int] = {}
        for parent in parents:
            counts[parent] = counts.get(parent, 0) + 1
        return np.array([1.0 / counts[parent] for parent in parents], dtype=np.float64)

    def _embedding(self, sequence_id: str) -> np.ndarray:
        if sequence_id in self._embedding_cache:
            self._embedding_cache.move_to_end(sequence_id)
            return self._embedding_cache[sequence_id]
        row = self.embeddings.get(sequence_id)
        if row is None:
            raise KeyError(f"no cached sequence features for {sequence_id}")
        payload = self.reader.read_artifact(row["artifact"])
        values = np.asarray(payload["embedding"], dtype=np.float32)
        self._embedding_cache[sequence_id] = values
        if len(self._embedding_cache) > 32:
            self._embedding_cache.popitem(last=False)
        return values

    def _plm_block(self, metadata: dict, residue_count: int) -> np.ndarray:
        if not self.config.use_plm:
            return np.zeros((residue_count, 0), dtype=np.float32)
        chains, positions = feat.sequence_rows(metadata)
        sequence_ids = feat.chain_sequence_ids(metadata)
        out = np.zeros((residue_count, 1280), dtype=np.float32)
        cache: dict[str, np.ndarray] = {}
        for row, (chain_id, position) in enumerate(zip(chains, positions, strict=True)):
            sequence_id = sequence_ids[chain_id]
            if sequence_id not in cache:
                cache[sequence_id] = self._embedding(sequence_id)
            values = cache[sequence_id]
            if not 0 <= position < values.shape[0]:
                raise IndexError("residue sequence index outside cached sequence features")
            out[row] = values[position]
        return out

    def _surface(self, part: dict, digest: str) -> dict:
        """Attach this partner's cached surface and its residue interpolation.

        The surface encoder works on patches, but every label is a residue, so each
        residue borrows from the ``surface_neighbours`` patch centres nearest its own
        centroid, weighted by inverse square distance. That is the propagation step the
        SurfBind paper uses to return from patches to points, applied to residues.
        """
        path = Path(self.config.surface_cache) / f"{digest}.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"no cached surface for graph {digest}; build it with "
                f"prepare_supervised_surfaces.py before training the fusion model"
            )
        with np.load(path) as stored:
            arrays = {name: stored[name] for name in stored.files}

        mapping = part["atom_to_residue"]
        residues = part["residue_count"]
        counts = np.bincount(mapping, minlength=residues).astype(np.float32)
        centroid = np.zeros((residues, 3), dtype=np.float32)
        np.add.at(centroid, mapping, part["positions"])
        centroid /= np.maximum(counts, 1.0)[:, None]

        centers = arrays["patch_centers"]
        neighbours = min(self.config.surface_neighbours, len(centers))
        distance, near = cKDTree(centers).query(centroid, k=neighbours)
        near = near.reshape(residues, neighbours).astype(np.int64)
        distance = distance.reshape(residues, neighbours).astype(np.float32)
        weight = np.maximum(distance, 1.0e-6) ** -2
        weight /= weight.sum(axis=1, keepdims=True)

        # Mean measured SASA per residue; zero where the source never measured it, which
        # the gate reads alongside the two branches.
        sasa = part["atom_feats"][:, feat.ATOM_SASA_INDEX]
        present = part["atom_feats"][:, feat.ATOM_SASA_PRESENT_INDEX]
        exposure = np.zeros(residues, dtype=np.float32)
        np.add.at(exposure, mapping, sasa * present)
        exposure /= np.maximum(counts, 1.0)

        arrays["surface_near"] = near
        arrays["surface_weight"] = weight
        arrays["residue_exposure"] = exposure
        return arrays

    def _partner(self, graph: dict, metadata: dict, cdr: dict | None) -> dict[str, np.ndarray]:
        residue_count = len(metadata["residues"])
        return {
            "positions": np.asarray(graph["positions"], dtype=np.float32),
            "atomic_numbers": np.asarray(graph["atomic_numbers"], dtype=np.int64),
            "formal_charge": np.asarray(graph["formal_charge"], dtype=np.float32),
            "aromatic": np.asarray(graph["aromatic"], dtype=np.float32),
            "bond_order": np.asarray(graph["bond_order"], dtype=np.float32),
            "atom_feats": feat.atom_features(graph),
            "edge_index": np.asarray(graph["edge_index"], dtype=np.int64),
            "edge_feats": feat.edge_features(graph),
            "edge_type": np.asarray(graph["edge_type"], dtype=np.int64),
            "atom_to_residue": np.asarray(graph["atom_to_residue"], dtype=np.int64),
            "residue_feats": feat.residue_features(graph, residue_count),
            "cdr_feats": feat.cdr_features(cdr, residue_count),
            "plm_feats": self._plm_block(metadata, residue_count),
            "heavy_complete": np.asarray(graph["heavy_complete"], dtype=bool),
            "residue_count": residue_count,
        }

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        reader = self.reader
        loaded = reader.load_example(record)
        cdr = None
        if self.config.use_cdr and "cdr" in record["artifacts"]:
            cdr = reader.read_artifact(record["artifacts"]["cdr"])

        antibody = self._partner(loaded["antibody"], loaded["antibody_metadata"], cdr)
        antigen = self._partner(loaded["antigen"], loaded["antigen_metadata"], None)
        if self.config.surface_cache:
            for side, part in (("antibody", antibody), ("antigen", antigen)):
                part["surface"] = self._surface(part, record["artifacts"][side]["sha256"])
        labels = loaded["labels"]

        epitope = np.asarray(labels["epitope_labels"], dtype=bool)
        if self.config.label_policy == "strict":
            epitope_mask = np.asarray(labels["strict_label_mask"], dtype=bool)
        else:
            epitope_mask = np.asarray(labels["observed_residue_mask"], dtype=bool)
        if self.config.rsa_threshold is not None:
            # Buried residues are dropped from scoring, not relabelled: an epitope
            # residue that falls below the threshold leaves the evaluation set entirely
            # rather than becoming a negative.
            epitope_mask = epitope_mask & surface_mask(
                np.asarray(loaded["antigen"]["residue_sasa"], dtype=np.float32),
                [r["name"] for r in loaded["antigen_metadata"]["residues"]],
                self.config.rsa_threshold,
            )

        return {
            "example_id": record["example_id"],
            "antibody": antibody,
            "antigen": antigen,
            "contact_pairs": np.asarray(labels["contact_pairs"], dtype=np.int64),
            "epitope_labels": epitope,
            "epitope_mask": epitope_mask,
            "antigen_heavy_complete": np.asarray(labels["antigen_heavy_complete"], dtype=bool),
            "antibody_heavy_complete": bool(np.asarray(labels["antibody_heavy_complete"]).item()),
        }


def _stack_partner(items: list[dict], key: str, use_plm: bool) -> dict[str, torch.Tensor]:
    """Concatenate atom-level tensors with offsets and record residue slots."""
    parts = [item[key] for item in items]
    atom_offset = 0
    residue_offset = 0
    edge_index, atom_to_residue = [], []
    residue_slot, residue_batch = [], []
    for example, part in enumerate(parts):
        atoms = part["atom_feats"].shape[0]
        residues = part["residue_count"]
        edge_index.append(part["edge_index"] + atom_offset)
        atom_to_residue.append(part["atom_to_residue"] + residue_offset)
        residue_slot.append(np.arange(residues, dtype=np.int64))
        residue_batch.append(np.full(residues, example, dtype=np.int64))
        atom_offset += atoms
        residue_offset += residues

    out = {
        "atom_feats": torch.from_numpy(np.concatenate([p["atom_feats"] for p in parts])),
        "edge_index": torch.from_numpy(np.concatenate(edge_index, axis=1)),
        "edge_feats": torch.from_numpy(np.concatenate([p["edge_feats"] for p in parts])),
        "edge_type": torch.from_numpy(np.concatenate([p["edge_type"] for p in parts])),
        "atom_to_residue": torch.from_numpy(np.concatenate(atom_to_residue)),
        "residue_feats": torch.from_numpy(np.concatenate([p["residue_feats"] for p in parts])),
        "cdr_feats": torch.from_numpy(np.concatenate([p["cdr_feats"] for p in parts])),
        "residue_slot": torch.from_numpy(np.concatenate(residue_slot)),
        "residue_batch": torch.from_numpy(np.concatenate(residue_batch)),
        "residue_counts": torch.tensor([p["residue_count"] for p in parts], dtype=torch.int64),
    }
    for name in ("positions", "atomic_numbers", "formal_charge", "aromatic", "bond_order"):
        out[name] = torch.from_numpy(np.concatenate([p[name] for p in parts]))
    if use_plm:
        out["plm_feats"] = torch.from_numpy(np.concatenate([p["plm_feats"] for p in parts]))
    else:
        out["plm_feats"] = torch.zeros(out["atom_to_residue"].shape[0], 0)
    if "surface" in parts[0]:
        out.update(_stack_surface(parts))
    return out


def _stack_surface(parts: list[dict]) -> dict:
    """Concatenate the partners' surface tables, offsetting every index they carry.

    Points and patches are flattened across the batch the same way atoms and residues
    are, so one surface-encoder pass covers the batch. Three index tables need shifting:
    point neighbours and patch membership address the point table, and each residue's
    chosen patches address the patch table.
    """
    point_offset = patch_offset = 0
    neighbors, members, near, patch_batch = [], [], [], []
    for example, part in enumerate(parts):
        surface = part["surface"]
        points = surface["points"].shape[0]
        patches = surface["patch_centers"].shape[0]
        neighbors.append(surface["point_neighbors"].astype(np.int64) + point_offset)
        members.append(surface["patch_member_index"].astype(np.int64) + point_offset)
        near.append(surface["surface_near"] + patch_offset)
        patch_batch.append(np.full(patches, example, dtype=np.int64))
        point_offset += points
        patch_offset += patches

    def joined(name: str, dtype=None) -> torch.Tensor:
        stacked = np.concatenate([part["surface"][name] for part in parts])
        return torch.from_numpy(stacked if dtype is None else stacked.astype(dtype))

    inputs = SurfaceInputs(
        points=joined("points", np.float32),
        normals=joined("normals", np.float32),
        curvature=joined("curvature", np.float32),
        chemistry=joined("chemistry", np.float32),
        point_neighbors=torch.from_numpy(np.concatenate(neighbors)),
        patch_centers=joined("patch_centers", np.float32),
        patch_members=torch.from_numpy(np.concatenate(members)),
        patch_batch=torch.from_numpy(np.concatenate(patch_batch)),
        n_chains=len(parts),
    )
    return {
        "surface": inputs,
        "surface_near": torch.from_numpy(np.concatenate(near)),
        "surface_weight": joined("surface_weight", np.float32),
        "residue_exposure": joined("residue_exposure", np.float32),
    }


def collate(items: list[dict], label_policy: str = "observed", use_plm: bool = True) -> dict:
    """Pad residue-level labels and masks; keep atom-level tensors concatenated."""
    size = len(items)
    max_ab = max(item["antibody"]["residue_count"] for item in items)
    max_ag = max(item["antigen"]["residue_count"] for item in items)

    epitope_labels = torch.zeros(size, max_ag)
    epitope_mask = torch.zeros(size, max_ag, dtype=torch.bool)
    contact_labels = torch.zeros(size, max_ab, max_ag)
    contact_mask = torch.zeros(size, max_ab, max_ag, dtype=torch.bool)

    for row, item in enumerate(items):
        n_ab = item["antibody"]["residue_count"]
        n_ag = item["antigen"]["residue_count"]
        epitope_labels[row, :n_ag] = torch.from_numpy(item["epitope_labels"].astype(np.float32))
        epitope_mask[row, :n_ag] = torch.from_numpy(item["epitope_mask"])

        pairs = item["contact_pairs"]
        if pairs.size:
            contact_labels[row, pairs[0], pairs[1]] = 1.0
        if label_policy == "strict":
            ab_ok = item["antibody"]["heavy_complete"] & item["antibody_heavy_complete"]
            ag_ok = item["antigen"]["heavy_complete"] & item["antigen_heavy_complete"]
            valid = torch.from_numpy(np.outer(ab_ok, ag_ok))
            # Observed positives stay scored even where completeness is unknown.
            valid = valid | (contact_labels[row, :n_ab, :n_ag] > 0)
        else:
            valid = torch.ones(n_ab, n_ag, dtype=torch.bool)
        contact_mask[row, :n_ab, :n_ag] = valid

    return {
        "size": size,
        "example_ids": [item["example_id"] for item in items],
        "antibody": _stack_partner(items, "antibody", use_plm),
        "antigen": _stack_partner(items, "antigen", use_plm),
        "epitope_labels": epitope_labels,
        "epitope_mask": epitope_mask,
        "contact_labels": contact_labels,
        "contact_mask": contact_mask,
    }


def move_to_device(batch: dict, device: torch.device) -> dict:
    def moved(value):
        if isinstance(value, torch.Tensor):
            return value.to(device, non_blocking=True)
        if isinstance(value, dict):
            return {key: moved(item) for key, item in value.items()}
        # SurfaceInputs carries its own tensors and knows how to move them.
        if hasattr(value, "to") and callable(value.to):
            return value.to(device)
        return value

    return {key: moved(value) for key, value in batch.items()}
