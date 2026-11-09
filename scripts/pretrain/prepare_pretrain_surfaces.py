"""Precompute and cache a molecular surface for every pdb_redo chain.

Surface generation costs roughly 90 seconds of CPU per chain, so generating on the fly
would dominate every training epoch. This script builds each chain's surface once and
stores it in tar shards that ``ReleaseReader`` can read back, alongside a manifest and a
provenance sidecar recording the exact configuration and code that produced them.

    source scripts/pretrain/env.sh
    uv run python scripts/pretrain/prepare_pretrain_surfaces.py \
        --release "$PRETRAIN_RELEASE" --out "$PRETRAIN_CACHE/surfaces-v1" --workers 32

Re-running resumes: chains already recorded in the manifest with a published shard are
skipped. The withheld ``test`` split is never read.
"""

import argparse
import hashlib
import io
import json
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import islice
from pathlib import Path

import numpy as np

from data.packaging.reader import ReleaseReader
from data.packaging.shards import Shards
from pretrain.config import READABLE_SPLITS, SurfaceConfig
from pretrain.data.graph import AtomicGraph
from pretrain.data.reader import chain_seed
from pretrain.surface.chemistry import point_chemistry
from pretrain.surface.generate import generate_surface

#: Identifies the cached artifact layout, so a reader can refuse an older cache.
CACHE_VERSION = 1

_WORKER: dict = {}


def _initialise(release: str, config: dict) -> None:
    """Give each worker process its own reader and configuration."""
    _WORKER["reader"] = ReleaseReader(Path(release))
    _WORKER["config"] = SurfaceConfig(**config)


def build_one(record: dict, base_seed: int) -> tuple[str, bytes | None, str | None]:
    """Generate one chain's cached surface payload.

    Input: a manifest record and the run's base seed. Output:
    ``(chain_id, npz_bytes, error)`` with exactly one of the last two set, so a single
    unprocessable chain is recorded as excluded instead of aborting the run.
    """
    chain_id = record["chain_id"]
    try:
        reader = _WORKER["reader"]
        config = _WORKER["config"]
        graph = AtomicGraph.from_release(
            chain_id,
            reader.read_artifact(record["artifacts"]["graph"]),
            reader.read_artifact(record["artifacts"]["metadata"]),
        )
        surface = generate_surface(
            graph.positions, graph.atomic_numbers, config, seed=chain_seed(chain_id, base_seed)
        )
        chemistry = point_chemistry(graph, surface, config)
        if len(chemistry) != surface.n_points:
            raise ValueError("chemistry rows must match surface points")
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            points=surface.points,
            normals=surface.normals,
            curvature=surface.curvature,
            point_to_atom=surface.point_to_atom,
            chemistry=chemistry,
            n_atoms=np.asarray(graph.n_atoms, dtype=np.int32),
            n_residues=np.asarray(graph.n_residues, dtype=np.int32),
        )
        return chain_id, buffer.getvalue(), None
    except Exception as error:  # noqa: BLE001 - recorded per chain, never swallowed
        return chain_id, None, f"{type(error).__name__}: {error}"


def load_records(release: Path, splits: tuple[str, ...]) -> list[dict]:
    """Select the complete pdb_redo chains of the requested splits.

    Output: one slim dict per chain holding only ``chain_id``, ``split`` and the two
    artifact references. The shipped manifest is 328 MB and holds roughly 295,000
    records; keeping them whole costs gigabytes of Python objects, so only the fields
    this script uses are retained.

    Raises ``ValueError`` if a withheld split is requested, so the test set cannot leak
    into pretraining through a command-line typo.
    """
    forbidden = sorted(set(splits) - set(READABLE_SPLITS))
    if forbidden:
        raise ValueError(f"Pretraining must not read the {forbidden} split(s)")
    manifest = release / "manifests/pdb_redo.jsonl"
    if not manifest.is_file():
        raise ValueError(f"Missing pdb_redo manifest: {manifest}")
    records = []
    with manifest.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("status") != "complete" or record.get("split") not in splits:
                continue
            artifacts = record["artifacts"]
            records.append(
                {
                    "chain_id": record["chain_id"],
                    "split": record["split"],
                    "artifacts": {
                        "graph": artifacts["graph"],
                        "metadata": artifacts["metadata"],
                    },
                }
            )
    if not records:
        raise ValueError(f"No complete chains for splits {splits}")
    return records


def resume_state(out: Path) -> tuple[list[dict], set[str]]:
    """Read the existing manifest and report which chains are already finished."""
    manifest = out / "manifest.jsonl"
    if not manifest.is_file():
        return [], set()
    retained, done = [], set()
    lines = manifest.read_text().splitlines()
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError("Corrupted non-final cache manifest record") from None
            continue  # A truncated final line from an interrupted run is rewritten.
        closed = record["status"] == "excluded" or (out / record["artifact"]["shard"]).is_file()
        if closed:
            retained.append(record)
            done.add(record["chain_id"])
    manifest.write_text("".join(json.dumps(r) + "\n" for r in retained))
    return retained, done


def write_provenance(out: Path, release: Path, config: SurfaceConfig, splits, seed: int) -> None:
    """Record the configuration and code that produced this cache."""
    import pretrain.surface.chemistry as chemistry_module
    import pretrain.surface.generate as generate_module

    sources = [Path(generate_module.__file__), Path(chemistry_module.__file__), Path(__file__)]
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "cache_version": CACHE_VERSION,
                "release": str(release),
                "splits": list(splits),
                "base_seed": seed,
                "surface_config": config.__dict__,
                "target_level": config.target_level,
                "code_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
                },
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    """Generate every requested chain's surface into resumable shards."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, help="Downloaded release root")
    parser.add_argument("--out", required=True, help="Cache directory; created if absent")
    parser.add_argument("--splits", nargs="+", default=["train", "validation"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=230224)
    parser.add_argument("--limit", type=int, help="Process at most this many chains")
    parser.add_argument(
        "--shard-count", type=int, default=1, help="Number of cooperating array tasks"
    )
    parser.add_argument(
        "--shard-index", type=int, default=0, help="This task's position in the array"
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 256:
        parser.error("workers must be between 1 and 256")
    if args.shard_count < 1:
        parser.error("shard-count must be at least 1")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("shard-index must lie in [0, shard-count)")

    release = Path(args.release).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = SurfaceConfig()

    records = load_records(release, tuple(args.splits))
    total = len(records)
    # Interleaved partitioning spreads large and small chains evenly across array tasks.
    records = records[args.shard_index :: args.shard_count]
    retained, done = resume_state(out)
    pending = [record for record in records if record["chain_id"] not in done]
    if args.limit:
        pending = pending[: args.limit]
    write_provenance(out, release, config, args.splits, args.seed)
    print(
        f"{total} chains selected; task {args.shard_index}/{args.shard_count} owns "
        f"{len(records)}, {len(done)} already cached, {len(pending)} to build",
        flush=True,
    )

    writers: dict[str, Shards] = {}
    built = len(retained)
    failed = sum(r["status"] == "excluded" for r in retained)
    tasks = iter(pending)
    with (
        ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_initialise,
            initargs=(str(release), config.__dict__),
        ) as pool,
        (out / "manifest.jsonl").open("a", buffering=1) as manifest,
    ):
        inflight = {
            pool.submit(build_one, record, args.seed): record
            for record in islice(tasks, args.workers * 2)
        }
        while inflight:
            finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for future in finished:
                record = inflight.pop(future)
                chain_id, payload, error = future.result()
                row = {"chain_id": chain_id, "split": record["split"]}
                if error:
                    row.update(status="excluded", reason=error)
                    failed += 1
                else:
                    split = record["split"]
                    if split not in writers:
                        writers[split] = Shards(out, "surfaces", split, resume=True)
                    key = hashlib.sha256(chain_id.encode()).hexdigest()[:16]
                    row.update(
                        status="complete",
                        artifact=writers[split].add(f"{key}/surface.npz", payload),
                    )
                manifest.write(json.dumps(row) + "\n")
                built += 1
                if built % 200 == 0:
                    print(f"  {built} chains, {failed} excluded", flush=True)
                nxt = next(tasks, None)
                if nxt is not None:
                    inflight[pool.submit(build_one, nxt, args.seed)] = nxt

    inventory = []
    for writer in writers.values():
        writer.close()
        inventory.extend(writer.inventory)
    (out / "shards.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(f"Done: {built} chains, {failed} excluded. Cache at {out}", flush=True)


if __name__ == "__main__":
    main()
