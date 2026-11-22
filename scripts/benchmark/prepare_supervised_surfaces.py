"""Cache pretraining-style molecular surfaces for the supervised partners.

The pretrained surface encoder expects the inputs the pretraining stage built, so the
supervised side has to build the same ones. Each partner is keyed by its graph SHA-256,
which the release already uses to identify an artifact, so the cache is shared between
splits and is safe to resume after a timeout.
"""

import argparse
import json
import os
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

from data.packaging.reader import ReleaseReader
from pretrain.config import PretrainConfig, SurfaceConfig
from pretrain.data.graph import AtomicGraph
from pretrain.data.reader import surface_neighbors
from pretrain.surface.chemistry import point_chemistry
from pretrain.surface.correspond import atom_neighborhoods
from pretrain.surface.generate import generate_surface
from pretrain.surface.patches import build_patches


def build(graph_npz, metadata, label, config, surface_config):
    """Every array the surface encoder needs, for one partner graph."""
    graph = AtomicGraph.from_release(label, graph_npz, metadata)
    surface = generate_surface(graph.positions, graph.atomic_numbers, surface_config, config.seed)
    chemistry = point_chemistry(graph, surface, surface_config)
    patches = build_patches(surface.points, config, label=label)
    correspondence = atom_neighborhoods(patches.centers, graph.positions, config)
    neighbors = surface_neighbors(surface, config)
    return {
        "points": surface.points,
        "normals": surface.normals,
        "curvature": surface.curvature,
        "point_to_atom": surface.point_to_atom,
        "chemistry": chemistry,
        "patch_centers": patches.centers,
        "patch_center_index": patches.center_index,
        "patch_member_index": patches.member_index,
        "correspondence_patch": correspondence.patch_index,
        "correspondence_atom": correspondence.atom_index,
        "correspondence_counts": correspondence.counts,
        "point_neighbors": neighbors,
    }


def partner_jobs(release: Path):
    """Distinct partner graphs across every complete example, in a stable order."""
    rows = [
        json.loads(line) for line in (release / "manifests/examples.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if r["status"] == "complete"]
    rows.sort(key=lambda r: r["example_id"])
    jobs, seen = [], set()
    for row in rows:
        for side in ("antibody", "antigen"):
            digest = row["artifacts"][side]["sha256"]
            # One partner graph is reused across complexes; build it once.
            if digest not in seen:
                seen.add(digest)
                jobs.append((row, side, digest))
    return jobs


def balanced_shard(jobs: list, shard: int, shards: int) -> list:
    """This shard's share, split by estimated cost rather than by position.

    Surface cost grows faster than linearly in atom count: the point cloud scales with
    atoms and farthest-point sampling is quadratic in points, so a 13,000-atom antigen
    costs orders of magnitude more than a 1,500-atom antibody. Dealing jobs round-robin
    by position therefore produces wildly uneven shards. In practice one shard held the
    whole expensive tail and ran for hours after the other thirty-one had exited, and
    the response - throwing more shards at it - meant 184 array tasks for 12,300
    surfaces, most of them doing nothing but parsing a 16 MiB manifest.

    Sorting by descending cost and repeatedly assigning to the lightest shard is the
    standard greedy bin-packing heuristic and bounds the worst shard near 4/3 of
    optimal. Atom counts come from the manifest, so this costs no graph reads.
    """
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError(f"shard {shard} is not inside 0..{shards - 1}")

    def cost(job) -> float:
        return float(job[0].get(f"{job[1]}_atoms", 0)) ** 2

    loads = [0.0] * shards
    buckets: list[list] = [[] for _ in range(shards)]
    for job in sorted(jobs, key=lambda job: -cost(job)):
        lightest = min(range(shards), key=lambda index: loads[index])
        buckets[lightest].append(job)
        loads[lightest] += cost(job)
    # Restore manifest order inside the bucket so a shard still reads its archives
    # roughly sequentially rather than seeking across the release.
    position = {job[2]: index for index, job in enumerate(jobs)}
    return sorted(buckets[shard], key=lambda job: position[job[2]])


def write_arrays(arrays: dict, target: Path, directory: Path) -> None:
    """Publish by atomic replacement so a killed shard leaves no half-written file."""
    handle, stem = tempfile.mkstemp(dir=directory, suffix=".tmp")
    os.close(handle)
    written = Path(stem + ".npz")
    try:
        np.savez_compressed(stem, **arrays)
        written.replace(target)
    finally:
        Path(stem).unlink(missing_ok=True)
        written.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    config, surface_config = PretrainConfig(), SurfaceConfig()
    jobs = balanced_shard(partner_jobs(args.release), args.shard, args.shards)
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"shard {args.shard}/{args.shards}: {len(jobs)} distinct partner graphs", flush=True)

    reader = ReleaseReader(args.release)
    done = failed = skipped = 0
    started = time.monotonic()
    for index, (row, side, digest) in enumerate(jobs):
        target = args.out / f"{digest}.npz"
        if target.exists():
            skipped += 1
            continue
        label = f"{row['example_id']}:{side}"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arrays = build(
                    reader.read_artifact(row["artifacts"][side]),
                    reader.read_artifact(row["artifacts"][side + "_metadata"]),
                    label,
                    config,
                    surface_config,
                )
        except Exception as error:  # noqa: BLE001 - one bad partner must not stop a shard
            failed += 1
            print(f"FAILED {label}: {type(error).__name__}: {error}", flush=True)
            continue
        write_arrays(arrays, target, args.out)
        done += 1
        if done % 25 == 0:
            rate = (time.monotonic() - started) / done
            remaining = (len(jobs) - skipped - done) * rate / 3600
            print(
                f"  {index + 1}/{len(jobs)} built={done} skipped={skipped} failed={failed} "
                f"{rate:.1f}s each, ~{remaining:.1f}h left",
                flush=True,
            )
    print(f"SHARD_DONE built={done} skipped={skipped} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
