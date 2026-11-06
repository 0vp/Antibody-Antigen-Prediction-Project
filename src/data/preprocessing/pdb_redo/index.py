"""Index every historical RDE chain against the acquired current coordinate mirror."""

import argparse
import hashlib
import inspect
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data.paths import data_root
from data.preprocessing.structures.parse import AA, read_block
from data.preprocessing.structures.sequences import full_sequences


def historical_members(metadata: Path):
    split_map = {}
    split = None
    for word in (metadata / "pdbredo_splits.txt").read_text().split():
        if word.startswith("["):
            split = word.strip("[]")
        else:
            split_map[word] = split
    group = None
    members = {}
    for word in (metadata / "pdbredo_clusters.txt").read_text().split():
        if word.startswith("["):
            group = word.strip("[]")
        else:
            pdb, chain = word.split(":", 1)
            members[(pdb.lower(), chain)] = {
                "cluster": group,
                "source_split": split_map.get(group, "unassigned"),
            }
    return members


def index_one(task):
    pdb, chains, raw = task
    path = Path(raw) / pdb[1:3] / pdb / f"{pdb}_final.cif"
    if not path.is_file():
        return [
            {"pdb_id": pdb, "author_chain_id": c, "status": "missing_structure", **m}
            for c, m in chains
        ]
    try:
        block = read_block(path)
        sequences = full_sequences(block)
        result = []
        for chain, meta in chains:
            if chain not in sequences:
                result.append(
                    {"pdb_id": pdb, "author_chain_id": chain, "status": "missing_chain", **meta}
                )
                continue
            sequence = sequences[chain]["sequence"]
            result.append(
                {
                    "chain_id": f"{pdb}:{chain}",
                    "pdb_id": pdb,
                    "author_chain_id": chain,
                    "sequence": sequence,
                    "sequence_id": hashlib.sha256(sequence.encode()).hexdigest(),
                    "length": len(sequence),
                    "source_path": path.relative_to(Path(raw)).as_posix(),
                    "status": "indexed",
                    **meta,
                }
            )
        return result
    except Exception as error:
        return [
            {
                "pdb_id": pdb,
                "author_chain_id": c,
                "status": "parse_failure",
                "reason": str(error),
                **m,
            }
            for c, m in chains
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--rebuild", action="store_true", help="Retain old index and rebuild it")
    args = parser.parse_args()
    root = data_root(args.data_root)
    raw = root / "raw/pdb_redo/snapshot-2026-11-05"
    members = historical_members(raw / "metadata")
    by_pdb = defaultdict(list)
    for (pdb, chain), meta in members.items():
        by_pdb[pdb].append((chain, meta))
    destination = root / "releases" / args.release_id / "pdb_redo/splits"
    destination.mkdir(parents=True, exist_ok=True)
    completed = set()
    index = destination / "chain-index.jsonl"
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + inspect.getsource(full_sequences).encode()
        + json.dumps(AA, sort_keys=True).encode()
        + (raw / "metadata/pdbredo_clusters.txt").read_bytes()
        + (raw / "metadata/pdbredo_splits.txt").read_bytes()
    ).hexdigest()
    run_path = destination / "chain-index-run.json"
    previous = json.loads(run_path.read_text()) if run_path.exists() else None
    if args.rebuild and index.exists():
        index.rename(destination / f"chain-index.previous-{time.time_ns()}.jsonl")
    elif index.exists() and (previous is None or previous["fingerprint"] != fingerprint):
        raise ValueError("Index implementation changed; rerun with --rebuild")
    run_path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "sequence_policy": (
                    "full entity sequences with first-model atom_site author/entity mapping"
                ),
                "historical_members": len(members),
                "snapshot": "2026-11-05",
            },
            indent=2,
        )
        + "\n"
    )
    if index.exists():
        for line in index.open():
            try:
                record = json.loads(line)
                completed.add((record["pdb_id"], record["author_chain_id"]))
            except json.JSONDecodeError:
                raise ValueError("Incomplete index record; repair before resuming") from None
    tasks = []
    for pdb, chains in sorted(by_pdb.items()):
        pending_chains = [(chain, meta) for chain, meta in chains if (pdb, chain) not in completed]
        if pending_chains:
            tasks.append((pdb, pending_chains, str(raw)))
    print("PDB entries:", len(by_pdb), "remaining:", len(tasks), flush=True)
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        index.open("a", buffering=1) as stream,
    ):
        for i, records in enumerate(pool.map(index_one, tasks, chunksize=4), 1):
            for record in records:
                stream.write(json.dumps(record) + "\n")
            if i % 250 == 0:
                print(i, records[0]["pdb_id"], flush=True)
    print("Index complete", flush=True)


if __name__ == "__main__":
    main()
