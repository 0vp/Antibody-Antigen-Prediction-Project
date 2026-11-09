"""Stream one split's chains shard by shard, without loading the corpus into memory.

Chains are grouped by the tar they live in and whole shards are handed to workers, so
each worker reads its archives sequentially instead of seeking across 209 tars. Shard
order and within-shard order are reshuffled every epoch from a seed derived from
``config.seed``, so a run is reproducible and a resumed run can skip to its epoch.
"""

import warnings
from collections.abc import Iterator

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

from pretrain.config import PretrainConfig, SurfaceConfig
from pretrain.data.reader import ChainLoader, ChainRecord, ChainSample


def group_by_shard(records: list[ChainRecord]) -> list[list[ChainRecord]]:
    """Group records into per-shard buckets, preserving a deterministic order.

    Input: the records to stream. Output: one list per distinct shard, ordered by shard
    name, each inner list ordered by chain identifier.
    """
    buckets: dict[str, list[ChainRecord]] = {}
    for record in records:
        buckets.setdefault(record.shard_key, []).append(record)
    return [sorted(buckets[key], key=lambda r: r.chain_id) for key in sorted(buckets)]


class PretrainChains(IterableDataset):
    """Iterable dataset over cached pdb_redo chains.

    Each worker takes a disjoint, interleaved slice of the shards, so no chain is
    emitted twice within an epoch and no two workers open the same archive.

    A chain that fails to load is skipped with a warning rather than aborting an epoch.
    The warning is the signal that reaches the parent process; ``failures`` counts only
    what the *calling* process saw, because a ``DataLoader`` worker increments its own
    copy of the dataset and that copy is discarded when the worker exits. Read it only
    when iterating the dataset directly.
    """

    def __init__(
        self,
        records: list[ChainRecord],
        config: PretrainConfig,
        surface_config: SurfaceConfig,
        shuffle: bool = True,
        epoch: int = 0,
    ):
        if not records:
            raise ValueError("cannot stream an empty record list")
        self.shards = group_by_shard(records)
        self.config = config
        self.surface_config = surface_config
        self.shuffle = shuffle
        self.epoch = epoch
        self.failures = 0

    def __len__(self) -> int:
        """Total chains across all shards; an upper bound if any chain fails to load."""
        return sum(len(shard) for shard in self.shards)

    def set_epoch(self, epoch: int) -> None:
        """Change the shuffling epoch, so each pass sees a different order."""
        self.epoch = epoch

    def _assigned_shards(self) -> list[list[ChainRecord]]:
        """Select this worker's interleaved slice of the shards."""
        info = get_worker_info()
        if info is None:
            return list(self.shards)
        return self.shards[info.id :: info.num_workers]

    def __iter__(self) -> Iterator[ChainSample]:
        """Yield validated samples, one shard at a time."""
        info = get_worker_info()
        worker = 0 if info is None else info.id
        rng = np.random.default_rng([self.config.seed, self.epoch, worker])
        shards = self._assigned_shards()
        order = rng.permutation(len(shards)) if self.shuffle else np.arange(len(shards))

        with ChainLoader(self.surface_config, self.config) as loader:
            for position in order:
                shard = list(shards[position])
                if self.shuffle:
                    shard = [shard[i] for i in rng.permutation(len(shard))]
                for record in shard:
                    try:
                        yield loader.load(record)
                    except (ValueError, KeyError, OSError) as error:
                        self.failures += 1
                        warnings.warn(
                            f"skipping {record.chain_id}: {type(error).__name__}: {error}",
                            stacklevel=2,
                        )
