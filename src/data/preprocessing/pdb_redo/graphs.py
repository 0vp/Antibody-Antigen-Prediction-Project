"""Generate every eligible historical chain graph directly into bounded output shards."""

import argparse
import gzip
import hashlib
import io
import itertools
import json
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from data.packaging.shards import Shards
from data.paths import data_root
from data.preprocessing.structures.chemistry import column, load_templates
from data.preprocessing.structures.parse import parse_partner, read_block
from graphs.construction import construct_graph

FIELDS = [
    "group_PDB",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "B_iso_or_equiv",
    "pdbx_formal_charge",
    "auth_seq_id",
    "auth_asym_id",
    "pdbx_PDB_model_num",
]


def process_pdb(task):
    rows, raw, chemistry = task
    source = Path(raw) / rows[0]["source_path"]
    results = []
    try:
        block = read_block(source)
        templates = load_templates(Path(chemistry))
        columns = {f: column(block, "_atom_site." + f) for f in FIELDS}
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        for row in rows:
            row = {
                **row,
                "source_coordinate_sha256": source_hash,
                "coordinate_snapshot": Path(raw).name,
            }
            try:
                partner = parse_partner(block, [row["author_chain_id"]], templates, columns)
                actual_ids = {chain["sequence_id"] for chain in partner["chains"].values()}
                row["actual_source_sequence_ids"] = sorted(actual_ids)
                if actual_ids != {row["sequence_id"]}:
                    raise ValueError(
                        "Source full-chain sequence changed since frozen eligibility index: "
                        f"expected={row['sequence_id']} actual={sorted(actual_ids)}"
                    )
                graph = construct_graph(partner, templates)
                flags = []
                ambiguous = int(graph["ambiguous_disulfide_candidate_pairs"].shape[1])
                suppressed = int(graph["suppressed_disulfide_candidate_pairs"].shape[1])
                if ambiguous:
                    flags.append("ambiguous_disulfide_candidates_not_assigned")
                if suppressed:
                    flags.append("disulfide_candidates_suppressed_by_explicit_connectivity")
                row = {
                    **row,
                    "graph_policy_version": 2,
                    "quality_flags": flags,
                    "ambiguous_disulfide_candidates": ambiguous,
                    "suppressed_disulfide_candidates": suppressed,
                }
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **graph)
                metadata = {
                    "residues": partner["residues"],
                    "chains": partner["chains"],
                    "source_kind": "observed",
                    "source_sha256": source_hash,
                    "coordinate_snapshot": Path(raw).name,
                    "frozen_sequence_id": row["sequence_id"],
                    "sequence_identity_verified": True,
                    "ignored_structure_links": partner.get("ignored_links", []),
                    "input_coordinate_policy": "centered single-chain coordinates",
                    "graph_policy_version": 2,
                    "quality_flags": flags,
                }
                results.append((row, buffer.getvalue(), json.dumps(metadata).encode(), None))
            except Exception as error:
                results.append((row, None, None, f"{type(error).__name__}: {error}"))
    except Exception as error:
        results = [(row, None, None, f"{type(error).__name__}: {error}") for row in rows]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--snapshot", default="2026-11-05")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    eligible_path = release / "pdb_redo/splits/eligible-chains.jsonl"
    if not args.snapshot or any(c not in "0123456789-" for c in args.snapshot):
        parser.error("snapshot must use digits and hyphens")
    raw_root = root / "raw/pdb_redo" / f"snapshot-{args.snapshot}"
    acquisition_path = raw_root / "acquisition.json"
    acquisition = json.loads(acquisition_path.read_text())
    if acquisition.get("status") != "complete":
        raise ValueError("Coordinate acquisition must complete before graph generation")
    eligible_hash = hashlib.sha256(eligible_path.read_bytes()).hexdigest()
    if acquisition.get("eligible_manifest_sha256", eligible_hash) != eligible_hash:
        raise ValueError("Coordinate acquisition does not match frozen eligible manifest")
    import data.preprocessing.structures.chemistry as chemistry_module
    import data.preprocessing.structures.parse as parse_module
    import graphs.construction as graph_module

    code_paths = [
        Path(__file__),
        Path(parse_module.__file__),
        Path(chemistry_module.__file__),
        Path(graph_module.__file__),
    ]
    fingerprint = hashlib.sha256(
        eligible_path.read_bytes()
        + acquisition_path.read_bytes()
        + b"".join(path.read_bytes() for path in code_paths)
    ).hexdigest()
    run_path = release / "provenance/pdbredo-graph-run.json"
    if run_path.exists() and json.loads(run_path.read_text())["fingerprint"] != fingerprint:
        raise ValueError(
            "Eligibility or graph implementation changed; "
            "use a fresh release rather than stale checkpoints"
        )
    run_path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "eligible_sha256": eligible_hash,
                "coordinate_snapshot": args.snapshot,
                "coordinate_acquisition_sha256": hashlib.sha256(
                    acquisition_path.read_bytes()
                ).hexdigest(),
                "coordinate_source": acquisition.get("source"),
                "source_identity_policy": "exact full-chain hash must match frozen sequence_id",
                "code_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths
                },
                "radius_angstrom": 5.0,
                "nearest_nonbonded_selection": 32,
                "neighbor_policy": "symmetric union of nearest-32; not a hard degree cap",
                "graph_policy_version": 2,
            },
            indent=2,
        )
        + "\n"
    )
    rows = [json.loads(line) for line in (release / "pdb_redo/splits/eligible-chains.jsonl").open()]
    missing_sources = sorted(
        {row["source_path"] for row in rows if not (raw_root / row["source_path"]).is_file()}
    )
    if missing_sources:
        raise ValueError(f"Acquired coordinate files are missing: {len(missing_sources)}")
    manifest = release / "manifests/pdb_redo.jsonl"
    retained = []
    completed_chains = set()
    if manifest.exists():
        lines = manifest.read_text().splitlines()
        for line_index, line in enumerate(lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if line_index != len(lines) - 1:
                    raise ValueError("Corrupted non-final manifest record") from None
                continue
            closed = record["status"] == "excluded" or all(
                (release / item["shard"]).is_file() for item in record["artifacts"].values()
            )
            if closed:
                retained.append(record)
                completed_chains.add(record["chain_id"])
        temporary = manifest.with_suffix(".recovered")
        temporary.write_text("".join(json.dumps(record) + "\n" for record in retained))
        temporary.replace(manifest)
    grouped = defaultdict(list)
    for row in rows:
        if row["chain_id"] not in completed_chains:
            grouped[row["pdb_id"]].append(row)
    tasks = iter(
        (group, str(raw_root), str(root / "raw/chemistry/ccd"))
        for _, group in sorted(grouped.items())
    )
    writers = {}
    count = len(retained)
    passed = sum(row["status"] == "complete" for row in retained)
    manifest = release / "manifests/pdb_redo.jsonl"
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        manifest.open("a", buffering=1) as output,
    ):
        pending = {
            pool.submit(process_pdb, task)
            for task in list(itertools.islice(tasks, args.workers * 2))
        }
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                pending.remove(future)
                for row, graph, metadata, error in future.result():
                    record = {k: v for k, v in row.items() if k not in ["sequence", "source_path"]}
                    record["parent_id"] = row["chain_id"]
                    record["source_kind"] = "observed"
                    if error:
                        record.update(status="excluded", reason=error)
                    else:
                        split = row["split"]
                        key = (
                            row["pdb_id"]
                            + "-"
                            + hashlib.sha256(row["chain_id"].encode()).hexdigest()[:16]
                        )
                        if split not in writers:
                            writers[split] = Shards(
                                release, "pdb_redo/canonical/graphs/atomic", split, resume=True
                            )
                        writer = writers[split]
                        record.update(
                            status="complete",
                            artifacts={
                                "graph": writer.add(f"{key}/graph.npz", graph),
                                "metadata": writer.add(
                                    f"{key}/metadata.json.gz",
                                    gzip.compress(metadata, compresslevel=1, mtime=0),
                                ),
                            },
                        )
                        passed += 1
                    output.write(json.dumps(record) + "\n")
                    count += 1
                    if count % 500 == 0:
                        print(count, "chains", passed, "complete", flush=True)
                following = next(tasks, None)
                if following is not None:
                    pending.add(pool.submit(process_pdb, following))
    inventory = []
    referenced = {
        item["shard"]
        for row in retained
        if row["status"] == "complete"
        for item in row["artifacts"].values()
    }
    for relative in sorted(referenced):
        path = release / relative
        inventory.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    for writer in writers.values():
        writer.close()
        inventory.extend(writer.inventory)
    (release / "manifests/pdbredo-shards.json").write_text(json.dumps(inventory, indent=2) + "\n")
    (release / "reports/pdbredo-processing.json").write_text(
        json.dumps(
            {
                "eligible_chains": len(rows),
                "processed_chains": passed,
                "excluded_chains": count - passed,
                "status": "complete",
            },
            indent=2,
        )
        + "\n"
    )
    print("PDB-REDO graphs complete", flush=True)


if __name__ == "__main__":
    main()
