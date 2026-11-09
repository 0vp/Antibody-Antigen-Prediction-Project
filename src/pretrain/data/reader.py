"""Pair the released atomic graphs with their cached surfaces.

The release manifest says where each chain's graph and metadata live; the surface cache
written by ``scripts/pretrain/prepare_pretrain_surfaces.py`` says where its precomputed
surface lives. This module joins the two on ``chain_id`` and hands back whole samples.

The cache is written by a Slurm array, so it is a set of self-contained ``part-*``
directories. A chain appearing in more than one part would mean two partitionings were
mixed in one cache directory, which is rejected rather than silently resolved.
"""

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from data.packaging.reader import ReleaseReader
from pretrain.config import READABLE_SPLITS, PretrainConfig, SurfaceConfig
from pretrain.data.graph import AtomicGraph
from pretrain.surface.correspond import Correspondence, atom_neighborhoods
from pretrain.surface.generate import Surface, generate_surface
from pretrain.surface.patches import Patches, build_patches

#: Arrays every cached surface payload must carry.
CACHED_ARRAYS = ("points", "normals", "curvature", "point_to_atom", "chemistry")


@dataclass(frozen=True, slots=True)
class ChainRecord:
    """Where one chain's graph, metadata and cached surface live.

    Declared with ``slots`` because a full run holds roughly 280,000 of these at once.
    """

    chain_id: str
    split: str
    release_root: Path
    graph_ref: dict
    metadata_ref: dict
    surface_root: Path | None = None
    surface_ref: dict | None = None

    @property
    def has_cached_surface(self) -> bool:
        """Whether a precomputed surface is available for this chain."""
        return self.surface_ref is not None

    @property
    def shard_key(self) -> str:
        """The shard this chain reads from, used to group work into sequential passes."""
        return self.graph_ref["shard"]


@dataclass(frozen=True)
class ChainSample:
    """One fully prepared chain: graph, surface, chemistry, patches and correspondence."""

    chain_id: str
    graph: AtomicGraph
    surface: Surface
    chemistry: NDArray[np.float32]
    patches: Patches
    correspondence: Correspondence
    point_neighbors: NDArray[np.int32]

    def validate(self) -> None:
        """Prove the six views describe the same chain."""
        points = self.surface.n_points
        if len(self.chemistry) != points:
            raise ValueError(f"{self.chain_id}: chemistry rows must match surface points")
        if int(self.surface.point_to_atom.max()) >= self.graph.n_atoms:
            raise ValueError(f"{self.chain_id}: point_to_atom leaves the atom table")
        if self.point_neighbors.ndim != 2 or self.point_neighbors.shape[0] != points:
            raise ValueError(f"{self.chain_id}: point_neighbors must be [P, K]")
        if int(self.point_neighbors.max()) >= points or int(self.point_neighbors.min()) < 0:
            raise ValueError(f"{self.chain_id}: point_neighbors leaves the point cloud")
        self.patches.validate(points)
        self.correspondence.validate(self.patches.n_patches, self.graph.n_atoms)


def read_release_records(release: Path, splits: tuple[str, ...]) -> dict[str, dict]:
    """Index the complete pdb_redo chains of the requested splits by ``chain_id``.

    Only the fields this stage uses are retained: the shipped manifest holds roughly
    295,000 records across 328 MB, and keeping them whole costs gigabytes.

    Raises ``ValueError`` if a withheld split is requested.
    """
    forbidden = sorted(set(splits) - set(READABLE_SPLITS))
    if forbidden:
        raise ValueError(f"Pretraining must not read the {forbidden} split(s)")
    manifest = release / "manifests/pdb_redo.jsonl"
    if not manifest.is_file():
        raise ValueError(f"Missing pdb_redo manifest: {manifest}")
    selected: dict[str, dict] = {}
    with manifest.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("status") != "complete" or record.get("split") not in splits:
                continue
            selected[record["chain_id"]] = {
                "split": record["split"],
                "graph": record["artifacts"]["graph"],
                "metadata": record["artifacts"]["metadata"],
            }
    if not selected:
        raise ValueError(f"No complete chains for splits {splits}")
    return selected


def read_cache_records(cache: Path) -> dict[str, tuple[Path, dict]]:
    """Index every cached surface by ``chain_id``.

    Input: the cache root holding ``part-*`` directories, or a single part directory.
    Output: ``chain_id -> (part_root, artifact_reference)``. Raises ``ValueError`` if a
    chain appears in two parts, which would mean two partitionings were mixed.

    Only chains whose shard is actually published are returned. ``Shards`` writes to a
    ``.partial`` file and renames it on close, so while the precompute is still running
    its manifest already names chains in a shard that does not exist yet. Returning
    those would make a training run skip almost every chain and report nothing but
    warnings, so they are withheld until their shard lands.
    """
    parts = sorted(cache.glob("part-*")) or [cache]
    found: dict[str, tuple[Path, dict]] = {}
    for part in parts:
        manifest = part / "manifest.jsonl"
        if not manifest.is_file():
            continue
        published: dict[str, bool] = {}
        with manifest.open() as stream:
            for line in stream:
                record = json.loads(line)
                if record.get("status") != "complete":
                    continue
                shard = record["artifact"]["shard"]
                if shard not in published:
                    published[shard] = (part / shard).is_file()
                if not published[shard]:
                    continue
                chain_id = record["chain_id"]
                if chain_id in found:
                    raise ValueError(
                        f"{chain_id} is cached in two parts ({found[chain_id][0]} and {part}); "
                        "the cache mixes partitionings and must be rebuilt"
                    )
                found[chain_id] = (part, record["artifact"])
    return found


def collect_records(
    release: Path,
    cache: Path | None,
    splits: tuple[str, ...],
    require_cache: bool = True,
    min_coverage: float = 0.0,
) -> list[ChainRecord]:
    """Join the release manifest with the surface cache.

    Input: the release root, an optional surface-cache root, the splits to read, and
    the minimum cached fraction the caller is willing to train on. Output: one
    ``ChainRecord`` per usable chain, ordered by shard then chain so that iteration
    reads each tar sequentially.

    With ``require_cache`` the result contains only chains whose surface is cached.
    Coverage -- the cached fraction of the eligible chains -- is always reported
    through :func:`cache_coverage`, and a coverage below ``min_coverage`` raises rather
    than silently training on part of the corpus. That silence is the failure this
    guard exists to prevent: a half-built cache otherwise yields a run that looks
    healthy and has seen a fraction of the data.
    """
    forbidden = sorted(set(splits) - set(READABLE_SPLITS))
    if forbidden:
        raise ValueError(f"Pretraining must not read the {forbidden} split(s)")
    manifest = release / "manifests/pdb_redo.jsonl"
    if not manifest.is_file():
        raise ValueError(f"Missing pdb_redo manifest: {manifest}")

    cached = read_cache_records(cache) if cache is not None else {}
    # The shipped manifest is 328 MB over roughly 295,000 rows. Streaming it and
    # keeping only the rows that survive both filters bounds memory by the number of
    # usable chains instead of by the size of the file.
    records = []
    eligible = 0
    with manifest.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("status") != "complete" or record.get("split") not in splits:
                continue
            eligible += 1
            part_ref = cached.get(record["chain_id"])
            if part_ref is None and require_cache:
                continue
            artifacts = record["artifacts"]
            records.append(
                ChainRecord(
                    chain_id=record["chain_id"],
                    split=record["split"],
                    release_root=release,
                    graph_ref=artifacts["graph"],
                    metadata_ref=artifacts["metadata"],
                    surface_root=part_ref[0] if part_ref else None,
                    surface_ref=part_ref[1] if part_ref else None,
                )
            )
    if not records:
        raise ValueError(
            f"No usable chains: {eligible} complete in the release for splits {splits}, "
            f"{len(cached)} cached, 0 of them in these splits with a published shard. "
            "Run scripts/pretrain/prepare_pretrain_surfaces.py first, and note that a "
            "shard still being written is deliberately not offered."
        )
    coverage = len(records) / eligible if eligible else 0.0
    if coverage < min_coverage:
        raise ValueError(
            f"Surface cache covers {coverage:.1%} of the {eligible} eligible chains in "
            f"splits {splits} ({len(records)} of {eligible}), below the required "
            f"{min_coverage:.1%}. Finish the precompute, or lower --min-coverage "
            "deliberately to train on a subset."
        )
    records.sort(key=lambda record: (record.shard_key, record.chain_id))
    return records


def cache_coverage(release: Path, cache: Path | None, splits: tuple[str, ...]) -> tuple[int, int]:
    """Report how much of a split the surface cache actually holds.

    Output: ``(cached, eligible)`` for the given splits. ``eligible`` counts the chains
    the release marks complete; ``cached`` counts those whose surface shard is
    published and therefore readable. Chains in a shard that is still being written are
    not counted, which is the same rule the loader applies.
    """
    records = collect_records(release, cache, splits, require_cache=True)
    everything = collect_records(release, None, splits, require_cache=False)
    return len(records), len(everything)


def chain_seed(chain_id: str, base: int) -> int:
    """Derive a stable per-chain random seed.

    Input: the chain identifier and a run's base seed. Output: a seed in ``[0, 2**32)``
    depending only on those two values.

    This is what makes a chain's surface identical however it was produced: by the
    precompute array on any worker, or on the fly inside a dataloader. Both paths call
    this, so a cached surface and a freshly generated one agree.
    """
    digest = hashlib.sha256(f"{base}:{chain_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def surface_neighbors(surface: Surface, config: PretrainConfig) -> NDArray[np.int32]:
    """Nearest surface points of every surface point, excluding itself.

    Input: a validated surface and the configuration. Output: ``[P, point_neighbors]``
    indices into the same cloud. Built here on CPU, once per chain and in parallel
    across dataloader workers, because the dense alternative on GPU would materialise a
    ``P x P`` distance matrix.

    When a cloud holds fewer points than the requested neighbourhood, the available
    neighbours are repeated so the array stays rectangular, and the shortfall is
    warned about rather than hidden.
    """
    from scipy.spatial import cKDTree

    points = surface.points.astype(np.float64)
    wanted = config.point_neighbors + 1  # The query returns the point itself first.
    available = min(wanted, len(points))
    if available < wanted:
        warnings.warn(
            f"surface has {len(points)} points, fewer than point_neighbors "
            f"{config.point_neighbors} plus itself; neighbours repeat",
            stacklevel=2,
        )
    found = np.atleast_2d(cKDTree(points).query(points, k=available, workers=1)[1])
    neighbors = found[:, 1:] if available > 1 else found
    if neighbors.shape[1] < config.point_neighbors:
        padding = np.repeat(neighbors[:, -1:], config.point_neighbors - neighbors.shape[1], axis=1)
        neighbors = np.concatenate([neighbors, padding], axis=1)
    return neighbors.astype(np.int32)


class ChainLoader:
    """Materialise samples, holding one reader per archive root.

    Construct one loader per dataloader worker and close it when the worker finishes;
    ``ReleaseReader`` keeps a bounded cache of open tar handles that must not be shared
    across processes.
    """

    def __init__(self, surface_config: SurfaceConfig, config: PretrainConfig):
        self.surface_config = surface_config
        self.config = config
        self._readers: dict[Path, ReleaseReader] = {}

    def _reader(self, root: Path) -> ReleaseReader:
        if root not in self._readers:
            self._readers[root] = ReleaseReader(root)
        return self._readers[root]

    def close(self) -> None:
        """Release every open archive handle."""
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()

    def __enter__(self) -> "ChainLoader":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def load_graph(self, record: ChainRecord) -> AtomicGraph:
        """Read and validate one chain's atomic graph."""
        reader = self._reader(record.release_root)
        return AtomicGraph.from_release(
            record.chain_id,
            reader.read_artifact(record.graph_ref),
            reader.read_artifact(record.metadata_ref),
        )

    def load_surface(
        self, record: ChainRecord, graph: AtomicGraph
    ) -> tuple[Surface, NDArray[np.float32]]:
        """Read the cached surface, or generate it when no cache entry exists.

        Output: ``(surface, chemistry)`` with ``chemistry`` of shape ``[P, 2]``. Raises
        ``ValueError`` if a cached payload is missing an array or disagrees with the
        graph it is paired with.
        """
        if not record.has_cached_surface:
            from pretrain.surface.chemistry import point_chemistry

            surface = generate_surface(
                graph.positions,
                graph.atomic_numbers,
                self.surface_config,
                seed=chain_seed(record.chain_id, self.config.seed),
            )
            return surface, point_chemistry(graph, surface, self.surface_config)

        payload = self._reader(record.surface_root).read_artifact(record.surface_ref)
        missing = sorted(set(CACHED_ARRAYS) - set(payload))
        if missing:
            raise ValueError(f"{record.chain_id}: cached surface lacks {missing}")
        if int(payload["n_atoms"]) != graph.n_atoms:
            raise ValueError(
                f"{record.chain_id}: cached surface was built for "
                f"{int(payload['n_atoms'])} atoms but the graph has {graph.n_atoms}"
            )
        surface = Surface(
            points=payload["points"],
            normals=payload["normals"],
            curvature=payload["curvature"],
            point_to_atom=payload["point_to_atom"],
        )
        surface.validate()
        return surface, payload["chemistry"]

    def load(self, record: ChainRecord) -> ChainSample:
        """Build one complete, validated sample.

        Patches and the atom correspondence are derived here rather than cached: both
        are cheap next to surface generation, and deriving them keeps the cache
        independent of the patch configuration.
        """
        graph = self.load_graph(record)
        surface, chemistry = self.load_surface(record, graph)
        patches = build_patches(surface.points, self.config, label=record.chain_id)
        correspondence = atom_neighborhoods(patches.centers, graph.positions, self.config)
        sample = ChainSample(
            chain_id=record.chain_id,
            graph=graph,
            surface=surface,
            chemistry=np.asarray(chemistry, dtype=np.float32),
            patches=patches,
            correspondence=correspondence,
            point_neighbors=surface_neighbors(surface, self.config),
        )
        sample.validate()
        return sample
