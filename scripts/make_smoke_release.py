"""Generate a tiny synthetic release that matches the published wire format.

This is a plumbing fixture, not science: coordinates, labels and sequence
features are random. It exists so the model code can be exercised end to end
without downloading the real release, and so a teammate can verify their
environment before paying for a GPU.

    uv run python scripts/make_smoke_release.py --out /tmp/smoke-release

The output satisfies ``data.packaging.reader.ReleaseReader``: uncompressed TAR
shards, non-pickle NPZ members and SHA-256 per artifact reference. Never report
a number measured on this fixture as a result.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PLM_DIM = 1280


class ShardWriter:
    """Collects members into one uncompressed TAR and returns references."""

    def __init__(self, root: Path, relative: str):
        self.root = root
        self.relative = relative
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        self.archive = tarfile.open(path, "w")

    def add(self, member: str, payload: bytes) -> dict:
        info = tarfile.TarInfo(member)
        info.size = len(payload)
        info.mtime = 0
        self.archive.addfile(info, io.BytesIO(payload))
        return {
            "shard": self.relative,
            "member": member,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def add_npz(self, member: str, arrays: dict) -> dict:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        return self.add(member, buffer.getvalue())

    def add_json(self, member: str, payload: dict) -> dict:
        return self.add(member, json.dumps(payload).encode())

    def close(self) -> None:
        self.archive.close()


def make_graph(rng: np.random.Generator, residues: int, with_sasa: bool) -> dict:
    """Random heavy-atom graph with covalent chain bonds and spatial neighbors."""
    atoms_per_residue = rng.integers(4, 9, size=residues)
    atom_to_residue = np.repeat(np.arange(residues), atoms_per_residue).astype(np.int32)
    n = int(atom_to_residue.size)
    # Place residues along a jittered path so spatial neighbors are meaningful.
    centers = np.cumsum(rng.normal(0.0, 2.0, size=(residues, 3)), axis=0)
    positions = (centers[atom_to_residue] + rng.normal(0.0, 1.2, size=(n, 3))).astype(np.float32)
    positions -= positions.mean(axis=0, keepdims=True)

    covalent = np.stack([np.arange(n - 1), np.arange(1, n)]).astype(np.int32)
    distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    close = np.argwhere(distances < 5.0).T.astype(np.int32)
    if close.shape[1] > 24 * n:
        close = close[:, rng.choice(close.shape[1], 24 * n, replace=False)]

    edge_index = np.concatenate([covalent, covalent[::-1], close], axis=1).astype(np.int32)
    covalent_count = 2 * covalent.shape[1]
    edge_type = np.concatenate(
        [np.zeros(covalent_count, dtype=np.int8), np.ones(close.shape[1], dtype=np.int8)]
    )
    edge_origin = np.where(edge_type == 0, 0, 4).astype(np.int8)
    bond_order = np.where(edge_type == 0, 1.0, 0.0).astype(np.float32)
    edge_distance = np.linalg.norm(
        positions[edge_index[0]] - positions[edge_index[1]], axis=1
    ).astype(np.float32)

    graph = {
        "positions": positions,
        "atomic_numbers": rng.choice([6, 7, 8, 16], size=n, p=[0.6, 0.2, 0.18, 0.02]).astype(
            np.int16
        ),
        "atom_names": np.array(["CA"] * n),
        "atom_to_residue": atom_to_residue,
        "formal_charge": np.zeros(n, dtype=np.int8),
        "aromatic": rng.random(n) < 0.15,
        "experimental_b_factor": rng.uniform(10.0, 60.0, size=n).astype(np.float32),
        "occupancy": np.ones(n, dtype=np.float32),
        "polymer_break_pairs": np.empty((2, 0), dtype=np.int32),
        "edge_index": edge_index,
        "edge_type": edge_type,
        "edge_origin": edge_origin,
        "bond_order": bond_order,
        "edge_distance": edge_distance,
        "heavy_complete": rng.random(residues) < 0.9,
        "backbone_complete": np.ones(residues, dtype=bool),
        "truncated_directed_neighbors": np.int64(0),
    }
    if with_sasa:
        atom_sasa = rng.uniform(0.0, 40.0, size=n).astype(np.float32)
        residue_sasa = np.zeros(residues, dtype=np.float32)
        np.add.at(residue_sasa, atom_to_residue, atom_sasa)
        graph["atom_sasa"] = atom_sasa
        graph["residue_sasa"] = residue_sasa
        graph["surface_mask"] = residue_sasa > 0
    return graph


def make_metadata(rng: np.random.Generator, residues: int, chains: list[str]) -> tuple[dict, dict]:
    """Residue table plus chain sequences, with some unresolved positions."""
    per_chain = max(residues // len(chains), 1)
    rows, chain_entries = [], {}
    remaining = residues
    for position, chain_id in enumerate(chains):
        count = per_chain if position < len(chains) - 1 else remaining
        remaining -= count
        # The full sequence is longer than the resolved residues: gaps are real.
        length = count + int(rng.integers(2, 8))
        sequence = "".join(rng.choice(list(AMINO_ACIDS), size=length))
        indices = np.sort(rng.choice(length, size=count, replace=False))
        for index in indices:
            rows.append(
                {
                    "chain_id": chain_id,
                    "author_chain_id": chain_id,
                    "label_seq_id": int(index) + 1,
                    "sequence_index": int(index),
                    "auth_seq_id": str(int(index) + 1),
                    "insertion_code": "",
                    "residue_name": "ALA",
                    "one_letter_code": sequence[index],
                }
            )
        inverse = [-1] * length
        chain_entries[chain_id] = {
            "sequence": sequence,
            "sequence_id": hashlib.sha256(sequence.encode()).hexdigest(),
            "sequence_to_residue": inverse,
        }
    metadata = {
        "residues": rows,
        "chains": chain_entries,
        "source_kind": "observed",
        "sequence_hashes": {k: v["sequence_id"] for k, v in chain_entries.items()},
    }
    return metadata, chain_entries


def build(out: Path, counts: dict[str, int], seed: int) -> None:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifests").mkdir(exist_ok=True)
    (out / "shared" / "embeddings").mkdir(parents=True, exist_ok=True)

    shard = ShardWriter(out, "sabdab2/canonical/shard-0000.tar")
    embedding_shard = ShardWriter(out, "shared/embeddings/shard-0000.tar")
    records, embedding_rows, seen_sequences = [], [], {}

    for split, total in counts.items():
        for index in range(total):
            example_id = f"smoke_{split}_{index:04d}"
            n_ab = int(rng.integers(30, 60))
            n_ag = int(rng.integers(40, 80))
            antibody = make_graph(rng, n_ab, with_sasa=True)
            antigen = make_graph(rng, n_ag, with_sasa=True)
            antibody_meta, antibody_chains = make_metadata(rng, n_ab, ["H", "L"])
            antigen_meta, antigen_chains = make_metadata(rng, n_ag, ["A"])

            # A contiguous antigen patch contacts a few antibody residues.
            start = int(rng.integers(0, max(n_ag - 10, 1)))
            epitope_rows = np.arange(start, min(start + int(rng.integers(5, 12)), n_ag))
            antibody_rows = rng.choice(n_ab, size=min(8, n_ab), replace=False)
            pairs = np.array(
                [[a, g] for g in epitope_rows for a in antibody_rows[: int(rng.integers(1, 4))]],
                dtype=np.int32,
            ).T
            epitope = np.zeros(n_ag, dtype=bool)
            epitope[epitope_rows] = True
            labels = {
                "contact_pairs": pairs,
                "epitope_labels": epitope,
                "strict_label_mask": epitope | (rng.random(n_ag) < 0.8),
                "observed_residue_mask": np.ones(n_ag, dtype=bool),
                "antigen_heavy_complete": antigen["heavy_complete"],
                "antibody_heavy_complete": np.bool_(True),
                "antibody_internal_sequence_complete": np.bool_(True),
                "strict_mask_has_negatives": np.bool_(True),
            }
            region = rng.integers(-1, 7, size=n_ab).astype(np.int8)
            cdr = {
                "cdr_region": region,
                "cdr_mapping_known": region >= 0,
                "cdr_mask": region > 0,
            }

            prefix = hashlib.sha256(example_id.encode()).hexdigest()[:8]
            artifacts = {
                "antibody": shard.add_npz(f"{prefix}/antibody.npz", antibody),
                "antigen": shard.add_npz(f"{prefix}/antigen.npz", antigen),
                "antibody_metadata": shard.add_json(f"{prefix}/antibody.json", antibody_meta),
                "antigen_metadata": shard.add_json(f"{prefix}/antigen.json", antigen_meta),
                "labels": shard.add_npz(f"{prefix}/labels.npz", labels),
                "cdr": shard.add_npz(f"{prefix}/cdr.npz", cdr),
            }
            records.append(
                {
                    "example_id": example_id,
                    "parent_id": example_id,
                    "split": split,
                    "group_id": index,
                    "source_kind": "observed",
                    "graph_policy_version": 2,
                    "artifacts": artifacts,
                }
            )

            for chains in (antibody_chains, antigen_chains):
                for chain in chains.values():
                    sequence_id = chain["sequence_id"]
                    if sequence_id in seen_sequences:
                        continue
                    sequence = chain["sequence"]
                    payload = {
                        "embedding": rng.normal(0.0, 1.0, size=(len(sequence), PLM_DIM)).astype(
                            np.float32
                        ),
                        "sequence": np.array(sequence),
                        "sequence_id": np.array(sequence_id),
                        "window_weight": np.ones(len(sequence), dtype=np.float32),
                    }
                    reference = embedding_shard.add_npz(f"{sequence_id[:8]}.npz", payload)
                    seen_sequences[sequence_id] = reference
                    embedding_rows.append(
                        {
                            "sequence_id": sequence_id,
                            "length": len(sequence),
                            "model": "smoke-fixture-not-esm2",
                            "dimension": PLM_DIM,
                            "artifact": reference,
                        }
                    )

    shard.close()
    embedding_shard.close()

    # Training-only views sharing a parent, so parent-aware sampling has something
    # to balance. The fixture reuses the parent's payloads; the real release stores
    # only the changed partner's graph and mapping.
    augmentations = []
    for record in [r for r in records if r["split"] == "train"][:3]:
        for view in range(2):
            augmentations.append(
                {
                    "example_id": f"{record['example_id']}__chi1_{view}",
                    "parent_id": record["example_id"],
                    "embedding_parent_id": record["example_id"],
                    "split": "train",
                    "status": "complete",
                    "variant_role": "antigen",
                    "augmentation_method": "sidechain-chi1-v1",
                    "artifacts": record["artifacts"],
                }
            )

    with (out / "manifests" / "examples.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    with (out / "manifests" / "augmentations.jsonl").open("w") as stream:
        for record in augmentations:
            stream.write(json.dumps(record) + "\n")
    with (out / "shared" / "embeddings" / "index.jsonl").open("w") as stream:
        for row in embedding_rows:
            stream.write(json.dumps(row) + "\n")
    (out / "release.json").write_text(
        json.dumps(
            {
                "release_id": "smoke-fixture",
                "status": "fixture",
                "published": False,
                "note": "Synthetic plumbing fixture. Not a training release.",
                "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {len(records)} examples and {len(embedding_rows)} sequences to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train", type=int, default=8)
    parser.add_argument("--validation", type=int, default=4)
    parser.add_argument("--test", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(
        Path(args.out),
        {"train": args.train, "validation": args.validation, "test": args.test},
        args.seed,
    )


if __name__ == "__main__":
    main()
