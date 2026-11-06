"""Exclude held-out PDBs, touched clusters, and sequence homologs before pretraining."""

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

from data.paths import data_root

FORMAT = "query,target,fident,alnlen,qcov,tcov,evalue"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_fasta(path: Path, sequences: dict) -> None:
    content = "".join(f">{key}\n{value}\n" for key, value in sorted(sequences.items()))
    if not path.is_file() or path.read_text() != content:
        path.write_text(content)


def search_command(query, target, output, temporary, identity, mode, targets, threads):
    return [
        "mmseqs",
        "easy-search",
        str(query),
        str(target),
        str(output),
        str(temporary),
        "--min-seq-id",
        str(identity),
        "-c",
        "0.8",
        "--cov-mode",
        str(mode),
        "--max-seqs",
        str(max(1, targets)),
        "--min-aln-len",
        "20",
        "--max-accept",
        "1",
        "--split-memory-limit",
        "4G",
        "-s",
        "7.5",
        "--threads",
        str(threads),
        "--format-output",
        FORMAT,
        "-e",
        "0.001",
        "-v",
        "1",
    ]


def alignment_hits(path: Path, queries: set, targets: set, identity: float, mode: int) -> set:
    """Validate imported alignments and return candidate query sequence IDs with hits."""
    hits = set()
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 7 or fields[0] not in queries or fields[1] not in targets:
                raise ValueError(f"Invalid alignment identity/schema: {path}:{line_number}")
            fraction, length, qcov, tcov, evalue = (
                float(fields[2]),
                int(fields[3]),
                float(fields[4]),
                float(fields[5]),
                float(fields[6]),
            )
            values = [fraction, qcov, tcov, evalue]
            coverage = min(qcov, tcov) if mode == 0 else tcov if mode == 1 else qcov
            if (
                not all(math.isfinite(value) for value in values)
                or not all(0 <= value <= 1.000001 for value in values[:3])
                or fraction + 0.000001 < identity
                or length < 20
                or coverage + 0.000001 < 0.8
                or not 0 <= evalue <= 0.001001
            ):
                raise ValueError(f"Alignment violates screening policy: {path}:{line_number}")
            hits.add(fields[0])
    return hits


def verify_external_inputs(provenance: dict, query: Path, target: Path, alignment: Path) -> None:
    if provenance.get("complete") is not True:
        raise ValueError("External backend provenance must attest complete successful execution")
    hashes = provenance.get("fasta_sha256", {})
    for path in [query, target]:
        if hashes.get(path.name) != digest(path):
            raise ValueError(f"External alignment input hash mismatch: {path.name}")
    if provenance.get("alignment_sha256", {}).get(alignment.name) != digest(alignment):
        raise ValueError(f"External alignment output hash mismatch: {alignment.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--supervised-alignments", nargs=2, type=Path, metavar=("COV1", "COV2"))
    parser.add_argument(
        "--internal-alignments", nargs=2, type=Path, metavar=("TRAIN", "VALIDATION")
    )
    parser.add_argument("--backend-provenance", type=Path)
    parser.add_argument("--prepare-internal", action="store_true")
    args = parser.parse_args()
    if (args.supervised_alignments or args.internal_alignments) and not args.backend_provenance:
        parser.error("External alignments require --backend-provenance")
    provenance = (
        json.loads(args.backend_provenance.read_text()) if args.backend_provenance else None
    )
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    splits = release / "pdb_redo/splits"
    rows = [json.loads(line) for line in (splits / "chain-index.jsonl").open()]
    indexed = [r for r in rows if r["status"] == "indexed"]
    heldout = set()
    for split in ["validation", "test"]:
        heldout.update((release / f"sabdab2/splits/{split}.txt").read_text().splitlines())
    pdb_ids = {identifier.split("_")[1][-4:].lower() for identifier in heldout}
    excluded_clusters = {r["cluster"] for r in rows if r["pdb_id"] in pdb_ids}
    seqs = {r["sequence_id"]: r["sequence"] for r in indexed}
    links = [
        json.loads(line) for line in (release / "shared/embeddings/sequence_links.jsonl").open()
    ]
    target_ids = {r["sequence_id"] for r in links if r["example_id"] in heldout}
    all_sequences = {
        r["sequence_id"]: r["sequence"]
        for r in map(json.loads, (release / "shared/embeddings/sequences.jsonl").open())
    }
    query = splits / "all-chains.fasta"
    target = splits / "heldout.fasta"
    write_fasta(query, seqs)
    write_fasta(target, {key: all_sequences[key] for key in target_ids})
    if not seqs or not target_ids:
        raise ValueError("Nonempty indexed and held-out sequence sets are required")
    commands = []
    alignment_files = {}
    exact_supervised_hits = set(seqs) & target_ids
    hits = set(exact_supervised_hits)
    for position, mode in enumerate((1, 2)):
        if args.supervised_alignments:
            path = args.supervised_alignments[position]
            verify_external_inputs(provenance, query, target, path)
        else:
            path = splits / f"heldout-homology-cov{mode}.tsv"
            command = search_command(
                query,
                target,
                path,
                splits / f"mmseqs-tmp-{mode}",
                0.4,
                mode,
                len(target_ids),
                args.threads,
            )
            print(
                f"Supervised held-out screen: coverage mode {mode}, "
                f"{len(seqs)} queries against {len(target_ids)} unique targets",
                flush=True,
            )
            subprocess.run(command, check=True)
            commands.append(command)
        hits.update(alignment_hits(path, set(seqs), target_ids, 0.4, mode))
        alignment_files[str(path)] = digest(path)
    homology_clusters = {r["cluster"] for r in indexed if r["sequence_id"] in hits}
    excluded_clusters |= homology_clusters
    remaining = [r for r in indexed if r["cluster"] not in excluded_clusters and r["length"] >= 25]
    internal_pairs = []
    for label, query_splits, target_splits in [
        ("train-vs-heldout", {"train"}, {"val", "test"}),
        ("validation-vs-test", {"val"}, {"test"}),
    ]:
        query_rows = [r for r in remaining if r["source_split"] in query_splits]
        target_rows = [r for r in remaining if r["source_split"] in target_splits]
        queries = {r["sequence_id"]: r["sequence"] for r in query_rows}
        targets = {r["sequence_id"]: r["sequence"] for r in target_rows}
        query_path = splits / f"{label}-query.fasta"
        target_path = splits / f"{label}-target.fasta"
        write_fasta(query_path, queries)
        write_fasta(target_path, targets)
        internal_pairs.append((label, query_rows, queries, targets, query_path, target_path))
    if args.prepare_internal:
        plan = {
            "status": "internal_screen_pending",
            "supervised_matching_sequences": len(hits),
            "supervised_excluded_clusters": len(excluded_clusters),
            "fasta_sha256": {
                path.name: digest(path)
                for _, _, _, _, query_path, target_path in internal_pairs
                for path in [query_path, target_path]
            },
            "pairs": [
                {
                    "label": label,
                    "queries": len(queries),
                    "targets": len(targets),
                    "query": str(query_path),
                    "target": str(target_path),
                    "identity": 0.5,
                    "coverage_mode": 0,
                    "coverage": 0.8,
                    "min_alignment_length": 20,
                    "evalue": 0.001,
                    "format_output": FORMAT,
                }
                for label, _, queries, targets, query_path, target_path in internal_pairs
            ],
        }
        (splits / "internal-screen-inputs.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps(plan, indent=2), flush=True)
        return
    internal_hits = set()
    for position, (label, query_rows, queries, targets, query_path, target_path) in enumerate(
        internal_pairs
    ):
        matching = set(queries) & set(targets)
        if queries and targets:
            if args.internal_alignments:
                path = args.internal_alignments[position]
                verify_external_inputs(provenance, query_path, target_path, path)
            else:
                path = splits / f"{label}.tsv"
                command = search_command(
                    query_path,
                    target_path,
                    path,
                    splits / f"{label}-tmp",
                    0.5,
                    0,
                    len(targets),
                    args.threads,
                )
                print(
                    f"Internal pretraining screen {label}: "
                    f"{len(queries)} queries against {len(targets)} unique targets",
                    flush=True,
                )
                subprocess.run(command, check=True)
                commands.append(command)
            matching.update(alignment_hits(path, set(queries), set(targets), 0.5, 0))
            alignment_files[str(path)] = digest(path)
        conflicting = {r["cluster"] for r in query_rows if r["sequence_id"] in matching}
        excluded_clusters.update(conflicting)
        internal_hits.update(conflicting)
    counts = Counter()
    with (
        (splits / "eligible-chains.jsonl").open("w") as output,
        (splits / "excluded-chains.jsonl").open("w") as excluded,
    ):
        for row in rows:
            reason = None
            if row["status"] != "indexed":
                reason = row["status"]
            elif row["cluster"] in excluded_clusters:
                reason = "heldout_pdb_or_homologous_cluster"
            elif row["length"] < 25:
                reason = "chain_shorter_than_25"
            elif row["source_split"] == "unassigned":
                reason = "unassigned_source_split"
            row["split"] = {"val": "validation"}.get(
                row.get("source_split"), row.get("source_split")
            )
            if reason:
                row["exclusion_reason"] = reason
                excluded.write(json.dumps(row) + "\n")
                counts[reason] += 1
            else:
                output.write(json.dumps(row) + "\n")
                counts["eligible"] += 1
    report = {
        "counts": dict(counts),
        "heldout_pdbs": len(pdb_ids),
        "excluded_clusters": len(excluded_clusters),
        "internal_conflicting_clusters": len(internal_hits),
        "homologous_sequences": len(hits),
        "exact_supervised_sequence_hits": len(exact_supervised_hits),
        "identity_threshold": 0.4,
        "coverage_query_or_target": 0.8,
        "minimum_alignment_length": 20,
        "internal_identity_threshold": 0.5,
        "internal_query_and_target_coverage": 0.8,
        "evalue_threshold": 0.001,
        "max_accepted_alignments_per_query": 1,
        "policy": "exclude whole historical clusters touched by held-out PDBs or matching chains",
        "limitations": [
            "historical 50%-identity clusters; not newly clustered current sequences",
            "sequence screening does not guarantee absence of remote structural homology",
            "exact hash exclusions are independent of sequence-search sensitivity",
        ],
        "commands": commands,
        "sequence_search_backend": provenance.get("backend") if provenance else "mmseqs-cpu-kmer",
        "backend_provenance": provenance,
        "alignment_sha256": alignment_files,
        "heldout_fasta_sha256": digest(target),
        "input_sha256": {
            path.relative_to(release).as_posix(): digest(path)
            for path in [
                splits / "chain-index.jsonl",
                release / "sabdab2/splits/validation.txt",
                release / "sabdab2/splits/test.txt",
                release / "shared/embeddings/sequence_links.jsonl",
                release / "shared/embeddings/sequences.jsonl",
            ]
        },
        "screen_implementation_sha256": digest(Path(__file__)),
    }
    (splits / "decontamination.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
