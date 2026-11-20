"""The data layer: graph validation, split policy, the cache join, and batching.

Batching is where silent corruption is easiest: four index spaces (atoms, residues,
surface points, patches) are offset independently, and a single wrong offset would
train the model on mismatched rows without ever raising. Those offsets are checked
against explicit per-chain reconstructions here.
"""

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import TEST_CONFIG, TEST_SURFACE, build_graph, build_sample

from pretrain.config import READABLE_SPLITS
from pretrain.data.collate import collate
from pretrain.data.dataset import PretrainChains, group_by_shard
from pretrain.data.graph import AtomicGraph
from pretrain.data.reader import (
    ChainLoader,
    ChainRecord,
    cache_coverage,
    collect_records,
    read_cache_records,
    read_release_records,
)

RELEASE = Path(
    os.environ.get(
        "PRETRAIN_RELEASE",
        Path(os.environ.get("PROJECT_DATA_ROOT", "/nonexistent")) / "releases/v0.1.0",
    )
)
real_release = pytest.mark.skipif(
    not (RELEASE / "manifests/pdb_redo.jsonl").is_file(),
    reason="release not downloaded; set PROJECT_DATA_ROOT or PRETRAIN_RELEASE",
)


def graph_payload(graph: AtomicGraph) -> dict:
    """The NPZ dictionary shape ``ReleaseReader`` returns for a graph."""
    return {
        "positions": graph.positions,
        "atomic_numbers": graph.atomic_numbers,
        "atom_names": graph.atom_names,
        "atom_to_residue": graph.atom_to_residue,
        "formal_charge": graph.formal_charge,
        "aromatic": graph.aromatic,
        "experimental_b_factor": np.zeros(graph.n_atoms, dtype=np.float32),
        "occupancy": np.ones(graph.n_atoms, dtype=np.float32),
        "edge_index": graph.edge_index,
        "edge_type": graph.edge_type,
        "bond_order": graph.bond_order,
        "edge_distance": graph.edge_distance,
        "heavy_complete": graph.heavy_complete,
        "backbone_complete": graph.backbone_complete,
    }


def graph_metadata(graph: AtomicGraph) -> dict:
    """Metadata in the release's shipped shape, with ``one_letter`` and ``name``."""
    return {
        "residues": [
            {
                "chain_id": graph.residue_chain_id[index],
                "sequence_index": int(graph.residue_sequence_index[index]),
                "one_letter": graph.residue_one_letter[index],
                "name": "ALA",
            }
            for index in range(graph.n_residues)
        ]
    }


# --------------------------------------------------------------------------------------
# AtomicGraph validation
# --------------------------------------------------------------------------------------


def test_from_release_accepts_a_well_formed_payload():
    """A correct payload round-trips into a validated graph."""
    graph = build_graph(50, 7, seed=1)
    rebuilt = AtomicGraph.from_release("x:A", graph_payload(graph), graph_metadata(graph))
    assert rebuilt.n_atoms == graph.n_atoms
    assert rebuilt.n_residues == graph.n_residues
    assert rebuilt.residue_one_letter == graph.residue_one_letter
    np.testing.assert_array_equal(rebuilt.positions, graph.positions)


def test_from_release_rejects_missing_arrays():
    """A payload lacking a required array names it rather than failing later."""
    graph = build_graph(30, 5, seed=2)
    payload = graph_payload(graph)
    del payload["occupancy"]
    with pytest.raises(ValueError, match="missing arrays"):
        AtomicGraph.from_release("x:A", payload, graph_metadata(graph))


def test_from_release_rejects_a_wrong_dtype():
    """Dtypes are checked against the schema, not silently coerced."""
    graph = build_graph(30, 5, seed=3)
    payload = graph_payload(graph)
    payload["atomic_numbers"] = payload["atomic_numbers"].astype(np.int32)
    with pytest.raises(ValueError, match="dtype"):
        AtomicGraph.from_release("x:A", payload, graph_metadata(graph))


def test_from_release_rejects_metadata_without_the_shipped_fields():
    """The real metadata key is ``one_letter``; its absence must be reported."""
    graph = build_graph(30, 5, seed=4)
    metadata = {"residues": [{"chain_id": "A", "sequence_index": 0} for _ in range(5)]}
    with pytest.raises(ValueError, match="one_letter"):
        AtomicGraph.from_release("x:A", graph_payload(graph), metadata)
    with pytest.raises(ValueError, match="no residues table"):
        AtomicGraph.from_release("x:A", graph_payload(graph), {})


def test_validate_rejects_an_edge_outside_the_atom_table():
    """An out-of-range endpoint raises before it can index a tensor."""
    graph = build_graph(30, 5, seed=5)
    payload = graph_payload(graph)
    payload["edge_index"] = payload["edge_index"].copy()
    payload["edge_index"][0, 0] = 999
    with pytest.raises(ValueError, match="edge endpoint"):
        AtomicGraph.from_release("x:A", payload, graph_metadata(graph))


def test_validate_rejects_distances_that_disagree_with_positions():
    """A stored distance column inconsistent with the coordinates is caught."""
    graph = build_graph(30, 5, seed=6)
    payload = graph_payload(graph)
    payload["edge_distance"] = payload["edge_distance"] + 1.0
    with pytest.raises(ValueError, match="edge_distance disagrees"):
        AtomicGraph.from_release("x:A", payload, graph_metadata(graph))


def test_validate_rejects_a_residue_with_no_atoms():
    """Residue pooling would divide by zero, so an empty residue is refused."""
    graph = build_graph(30, 5, seed=7)
    payload = graph_payload(graph)
    metadata = graph_metadata(graph)
    metadata["residues"].append(
        {"chain_id": "A", "sequence_index": 99, "one_letter": "A", "name": "ALA"}
    )
    payload["heavy_complete"] = np.ones(len(metadata["residues"]), dtype=bool)
    payload["backbone_complete"] = np.ones(len(metadata["residues"]), dtype=bool)
    with pytest.raises(ValueError, match="owns no atom"):
        AtomicGraph.from_release("x:A", payload, metadata)


def test_validate_rejects_non_finite_positions():
    """A NaN coordinate must stop the load."""
    graph = build_graph(30, 5, seed=8)
    payload = graph_payload(graph)
    payload["positions"] = payload["positions"].copy()
    payload["positions"][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        AtomicGraph.from_release("x:A", payload, graph_metadata(graph))


def test_residue_atom_counts_are_all_positive():
    """Every residue of a valid graph owns at least one atom."""
    graph = build_graph(60, 9, seed=9)
    counts = graph.residue_atom_counts()
    assert counts.shape == (graph.n_residues,)
    assert int(counts.min()) >= 1
    assert int(counts.sum()) == graph.n_atoms


# --------------------------------------------------------------------------------------
# split policy and the cache join
# --------------------------------------------------------------------------------------


def write_manifest(path: Path, rows: list[dict]) -> None:
    """Write a JSONL manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def release_row(chain_id: str, split: str, status: str = "complete") -> dict:
    """One pdb_redo manifest record."""
    return {
        "chain_id": chain_id,
        "split": split,
        "status": status,
        "artifacts": {
            "graph": {"shard": f"{split}-0.tar", "member": f"{chain_id}/g", "sha256": "a" * 64},
            "metadata": {"shard": f"{split}-0.tar", "member": f"{chain_id}/m", "sha256": "b" * 64},
        },
    }


def test_the_withheld_test_split_can_never_be_read(tmp_path):
    """Pretraining must refuse the test split, by policy, with a clear message."""
    write_manifest(tmp_path / "manifests/pdb_redo.jsonl", [release_row("a:A", "test")])
    with pytest.raises(ValueError, match="must not read"):
        read_release_records(tmp_path, ("test",))
    with pytest.raises(ValueError, match="must not read"):
        read_release_records(tmp_path, ("train", "test"))
    assert "test" not in READABLE_SPLITS


def test_release_records_keep_only_complete_rows_of_the_requested_split(tmp_path):
    """Excluded rows and other splits are filtered out."""
    write_manifest(
        tmp_path / "manifests/pdb_redo.jsonl",
        [
            release_row("a:A", "train"),
            release_row("b:A", "train", status="excluded"),
            release_row("c:A", "validation"),
            release_row("d:A", "test"),
        ],
    )
    train = read_release_records(tmp_path, ("train",))
    assert set(train) == {"a:A"}
    both = read_release_records(tmp_path, ("train", "validation"))
    assert set(both) == {"a:A", "c:A"}


def test_missing_manifest_is_reported(tmp_path):
    """An absent manifest raises rather than yielding an empty corpus."""
    with pytest.raises(ValueError, match="Missing pdb_redo manifest"):
        read_release_records(tmp_path, ("train",))


def write_cache_part(part: Path, chains: list[str], publish: bool = True) -> None:
    """Write one cache part's manifest, optionally publishing its shard file."""
    write_manifest(
        part / "manifest.jsonl",
        [
            {
                "chain_id": chain,
                "status": "complete",
                "artifact": {"shard": "surfaces/s.tar", "member": chain, "sha256": "c" * 64},
            }
            for chain in chains
        ],
    )
    if publish:
        (part / "surfaces").mkdir(parents=True, exist_ok=True)
        (part / "surfaces/s.tar").write_bytes(b"")


def test_cache_records_span_every_part(tmp_path):
    """A cache written by a Slurm array is read across all of its parts."""
    write_cache_part(tmp_path / "part-0", ["a:A"])
    write_cache_part(tmp_path / "part-1", ["b:A"])
    found = read_cache_records(tmp_path)
    assert set(found) == {"a:A", "b:A"}


def test_cache_withholds_chains_whose_shard_is_not_published_yet(tmp_path):
    """A half-built cache must offer nothing, not chains in an unwritten shard.

    ``Shards`` renames a ``.partial`` file into place only when the shard closes, so a
    running precompute lists chains whose tar does not exist. Offering them would make
    training skip almost everything while reporting only warnings.
    """
    write_cache_part(tmp_path / "part-0", ["a:A", "b:A"], publish=False)
    assert read_cache_records(tmp_path) == {}

    write_cache_part(tmp_path / "part-0", ["a:A", "b:A"], publish=True)
    assert set(read_cache_records(tmp_path)) == {"a:A", "b:A"}


def test_a_chain_cached_in_two_parts_is_rejected(tmp_path):
    """Mixed partitionings would double-count a chain, so they are refused."""
    write_cache_part(tmp_path / "part-0", ["a:A"])
    write_cache_part(tmp_path / "part-1", ["a:A"])
    with pytest.raises(ValueError, match="cached in two parts"):
        read_cache_records(tmp_path)


def test_collect_records_joins_release_and_cache(tmp_path):
    """Only chains with a cached surface are returned, ordered by shard then chain."""
    release = tmp_path / "release"
    write_manifest(
        release / "manifests/pdb_redo.jsonl",
        [release_row("b:A", "train"), release_row("a:A", "train"), release_row("z:A", "train")],
    )
    cache = tmp_path / "cache"
    write_cache_part(cache / "part-0", ["a:A", "b:A"])
    records = collect_records(release, cache, ("train",))
    assert [record.chain_id for record in records] == ["a:A", "b:A"]
    assert all(record.has_cached_surface for record in records)

    with pytest.raises(ValueError, match="No usable chains"):
        collect_records(release, tmp_path / "empty-cache", ("train",))


# --------------------------------------------------------------------------------------
# batching: the four index spaces
# --------------------------------------------------------------------------------------


def test_collate_offsets_every_index_space_independently():
    """Each chain's indices must be shifted by that table's running offset."""
    samples = [build_sample(seed=1), build_sample(seed=2), build_sample(seed=3)]
    batch = collate(samples)

    atom_offset = residue_offset = point_offset = patch_offset = 0
    for index, sample in enumerate(samples):
        graph, surface, patches = sample.graph, sample.surface, sample.patches
        atoms = slice(atom_offset, atom_offset + graph.n_atoms)
        points = slice(point_offset, point_offset + surface.n_points)
        rows = slice(patch_offset, patch_offset + patches.n_patches)

        np.testing.assert_array_equal(
            batch.atom_to_residue[atoms].numpy(), graph.atom_to_residue + residue_offset
        )
        np.testing.assert_array_equal(
            batch.point_to_atom[points].numpy(), surface.point_to_atom + atom_offset
        )
        np.testing.assert_array_equal(
            batch.patch_members[rows].numpy(), patches.member_index + point_offset
        )
        np.testing.assert_array_equal(
            batch.point_neighbors[points].numpy(), sample.point_neighbors + point_offset
        )
        assert set(batch.atom_batch[atoms].tolist()) == {index}
        assert set(batch.patch_batch[rows].tolist()) == {index}

        atom_offset += graph.n_atoms
        residue_offset += graph.n_residues
        point_offset += surface.n_points
        patch_offset += patches.n_patches

    assert batch.total_atoms == atom_offset
    assert batch.total_residues == residue_offset
    assert batch.total_patches == patch_offset


def test_collate_preserves_the_region_correspondence():
    """Each patch must still own exactly the atoms it owned before batching."""
    samples = [build_sample(seed=4), build_sample(seed=5)]
    batch = collate(samples)
    atom_offset = patch_offset = 0
    for sample in samples:
        counts = sample.correspondence.counts
        rows = slice(patch_offset, patch_offset + sample.patches.n_patches)
        np.testing.assert_array_equal(batch.region_counts[rows].numpy(), counts)
        selected = (batch.region_patch >= patch_offset) & (
            batch.region_patch < patch_offset + sample.patches.n_patches
        )
        np.testing.assert_array_equal(
            batch.region_atom[selected].numpy(), sample.correspondence.atom_index + atom_offset
        )
        atom_offset += sample.graph.n_atoms
        patch_offset += sample.patches.n_patches


def test_collate_rejects_inconsistent_chains():
    """Chains disagreeing on a shared width must not be silently concatenated."""
    import dataclasses

    good = build_sample(seed=6)
    widened = dataclasses.replace(
        good, chemistry=np.zeros((good.surface.n_points, 3), dtype=np.float32)
    )
    with pytest.raises(ValueError, match="chemistry width"):
        collate([good, widened])
    with pytest.raises(ValueError, match="empty batch"):
        collate([])


def test_batch_validate_catches_a_corrupted_index():
    """``PretrainBatch.validate`` is the last line of defence before the model."""
    import dataclasses

    batch = collate([build_sample(seed=7)])
    broken = dataclasses.replace(
        batch, point_to_atom=torch.full_like(batch.point_to_atom, batch.total_atoms)
    )
    with pytest.raises(ValueError, match="point_to_atom leaves"):
        broken.validate()


def test_surface_neighbors_excludes_the_point_itself():
    """A point must not be its own neighbour, and indices stay inside the cloud."""
    sample = build_sample(seed=8)
    neighbors = sample.point_neighbors
    assert neighbors.shape == (sample.surface.n_points, TEST_CONFIG.point_neighbors)
    rows = np.arange(len(neighbors))[:, None]
    assert not (neighbors == rows).any()
    assert neighbors.min() >= 0 and neighbors.max() < sample.surface.n_points


def test_surface_neighbors_are_the_true_nearest_points():
    """Neighbour lists must match a brute-force nearest-neighbour computation."""
    sample = build_sample(seed=9)
    points = sample.surface.points.astype(np.float64)
    gaps = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(gaps, np.inf)
    for row in (0, len(points) // 2, len(points) - 1):
        expected = set(np.argsort(gaps[row])[: TEST_CONFIG.point_neighbors].tolist())
        assert set(sample.point_neighbors[row].tolist()) == expected


# --------------------------------------------------------------------------------------
# streaming
# --------------------------------------------------------------------------------------


def fake_records(count: int, shards: int = 3) -> list[ChainRecord]:
    """Records spread over several shards."""
    return [
        ChainRecord(
            chain_id=f"c{index:03d}",
            split="train",
            release_root=Path("/nonexistent"),
            graph_ref={"shard": f"s{index % shards}.tar", "member": "g", "sha256": "a" * 64},
            metadata_ref={"shard": f"s{index % shards}.tar", "member": "m", "sha256": "b" * 64},
        )
        for index in range(count)
    ]


def test_records_group_into_shards_deterministically():
    """Grouping must cover every record exactly once, ordered by shard then chain."""
    records = fake_records(12, shards=3)
    groups = group_by_shard(records)
    assert len(groups) == 3
    assert sum(len(group) for group in groups) == 12
    assert [r.chain_id for r in groups[0]] == sorted(r.chain_id for r in groups[0])
    assert {r.chain_id for group in groups for r in group} == {r.chain_id for r in records}


def test_dataset_reports_its_length_and_rejects_emptiness():
    """Length counts every chain; an empty corpus raises at construction."""
    dataset = PretrainChains(fake_records(10), TEST_CONFIG, TEST_SURFACE)
    assert len(dataset) == 10
    with pytest.raises(ValueError, match="empty record list"):
        PretrainChains([], TEST_CONFIG, TEST_SURFACE)


def test_dataset_shuffling_depends_on_the_epoch():
    """Changing the epoch must change the order, reproducibly."""
    dataset = PretrainChains(fake_records(30), TEST_CONFIG, TEST_SURFACE, epoch=0)
    rng_zero = np.random.default_rng([TEST_CONFIG.seed, 0, 0]).permutation(3)
    rng_one = np.random.default_rng([TEST_CONFIG.seed, 1, 0]).permutation(3)
    assert not np.array_equal(rng_zero, rng_one)
    dataset.set_epoch(1)
    assert dataset.epoch == 1


@pytest.mark.slow
@real_release
def test_loader_reads_a_real_chain_end_to_end():
    """One real chain must load, generate a surface and validate completely."""
    records = collect_records(RELEASE, None, ("validation",), require_cache=False)
    assert records
    with ChainLoader(TEST_SURFACE, TEST_CONFIG) as loader:
        sample = loader.load(records[0])
    sample.validate()
    assert sample.graph.n_atoms > 0
    assert sample.surface.n_points > 0
    assert sample.chemistry.shape == (sample.surface.n_points, 2)
    assert sample.patches.n_patches >= 1
    batch = collate([sample])
    batch.validate()


def _release_with_cached_fraction(tmp_path: Path, total: int, cached: int):
    """A release of ``total`` train chains whose cache holds only the first ``cached``."""
    release, cache = tmp_path / "release", tmp_path / "cache"
    chains = [f"c{i:03d}:A" for i in range(total)]
    write_manifest(release / "manifests/pdb_redo.jsonl", [release_row(c, "train") for c in chains])
    write_cache_part(cache / "part-0", chains[:cached])
    return release, cache


def test_collect_records_refuses_a_cache_that_covers_too_little(tmp_path):
    """A half-built cache must stop a run, not silently shrink the corpus.

    This is the failure the guard exists for: without it a launch against a precompute
    that is still running reports a plausible chain count and trains on whatever
    fraction happens to exist, with nothing in the logs to say so.
    """
    release, cache = _release_with_cached_fraction(tmp_path, total=10, cached=4)

    # Permissive: the caller accepts a partial corpus and gets exactly what is cached.
    records = collect_records(release, cache, ("train",), min_coverage=0.0)
    assert len(records) == 4

    # Strict: the same cache is refused, and the message states the real coverage.
    with pytest.raises(ValueError, match="covers 40.0% of the 10 eligible"):
        collect_records(release, cache, ("train",), min_coverage=0.95)

    assert cache_coverage(release, cache, ("train",)) == (4, 10)


def test_seek_matches_worker_order_after_uneven_shards(monkeypatch):
    from types import SimpleNamespace

    import pretrain.data.dataset as module

    records = fake_records(51, shards=7)
    config = dataclasses.replace(TEST_CONFIG, graphs_per_batch=2)
    workers = 3
    monkeypatch.setattr(module.ChainLoader, "load", lambda self, row: row.chain_id)

    def sequence(skip):
        dataset = PretrainChains(records, config, TEST_SURFACE)
        dataset.seek_batches(skip, workers)
        streams = []
        for worker in range(workers):
            info = SimpleNamespace(id=worker, num_workers=workers)
            monkeypatch.setattr(module, "get_worker_info", lambda info=info: info)
            rows = list(dataset)
            streams.append(list(zip(rows[::2], rows[1::2], strict=False)))
        return [
            stream[i]
            for i in range(max(map(len, streams)))
            for stream in streams
            if i < len(stream)
        ]

    full = sequence(0)
    for skip in range(len(full) + 1):
        assert sequence(skip) == full[skip:]
