"""Freeze an audited CPU screen and conservatively add supervised GPU exclusions."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from data.paths import data_root
from data.preprocessing.pdb_redo.screen import (
    alignment_hits,
    digest,
    verify_external_inputs,
)

REFERENCE_FILES = (
    "eligible-chains.jsonl",
    "excluded-chains.jsonl",
    "decontamination.json",
    "heldout-homology-cov1.tsv",
    "heldout-homology-cov2.tsv",
    "train-vs-heldout.tsv",
    "validation-vs-test.tsv",
)
FASTA_FILES = (
    "all-chains.fasta",
    "heldout.fasta",
    "train-vs-heldout-query.fasta",
    "train-vs-heldout-target.fasta",
    "validation-vs-test-query.fasta",
    "validation-vs-test-target.fasta",
)
CODE_HASH_CAVEAT = (
    "The original CPU process loaded screen.py before external-backend support was added; "
    "its report hashes the on-disk file at serialization, not the initially loaded revision. "
    "Treat that source hash as informational. Exact commands, outputs, input hashes and an "
    "independent reconstruction of the full baseline eligible set are preserved."
)


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def fasta_ids(path):
    with path.open() as stream:
        return {line[1:].strip() for line in stream if line.startswith(">")}


def freeze(release):
    splits = release / "pdb_redo/splits"
    destination = splits / "cpu-reference"
    freeze_path = destination / "freeze.json"
    if freeze_path.is_file():
        frozen = json.loads(freeze_path.read_text())
        for name, expected in frozen["file_sha256"].items():
            if digest(destination / name) != expected:
                raise ValueError(f"Frozen CPU reference changed: {name}")
        return frozen
    audit = json.loads((release / "reports/pdbredo-cpu-reference-audit.json").read_text())
    if audit["status"] != "pass":
        raise ValueError("A passing independent CPU baseline audit is required")
    for name, expected in audit["input_sha256"].items():
        if digest(splits / name) != expected:
            raise ValueError(f"CPU baseline no longer matches independent audit: {name}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in REFERENCE_FILES:
        shutil.copyfile(splits / name, destination / name)
    shutil.copyfile(
        release / "reports/pdbredo-cpu-reference-audit.json", destination / "audit.json"
    )
    frozen = {
        "status": "complete",
        "eligible_chains": audit["eligible_chains"],
        "historical_rows": audit["historical_rows"],
        "file_sha256": {
            name: digest(destination / name) for name in (*REFERENCE_FILES, "audit.json")
        },
        "fasta_sha256": {name: digest(splits / name) for name in FASTA_FILES},
        "input_sha256": json.loads((splits / "decontamination.json").read_text())["input_sha256"],
        "cpu_implementation_hash_caveat": CODE_HASH_CAVEAT,
        "policy": (
            "Immutable independently audited CPU baseline; final hybrid output may only remove "
            "additional whole clusters. Retain all original internal exclusions even if removing "
            "GPU hits would make some of them unnecessary."
        ),
    }
    freeze_path.write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def finalize(release, alignments, provenance_path):
    splits = release / "pdb_redo/splits"
    reference = splits / "cpu-reference"
    frozen = freeze(release)
    for name, expected in frozen["input_sha256"].items():
        if digest(release / name) != expected:
            raise ValueError(f"Original screen input changed: {name}")
    for name, expected in frozen["fasta_sha256"].items():
        if digest(splits / name) != expected:
            raise ValueError(f"Original screen FASTA changed: {name}")
    provenance = json.loads(provenance_path.read_text())
    query, target = splits / "all-chains.fasta", splits / "heldout.fasta"
    query_ids, target_ids = fasta_ids(query), fasta_ids(target)
    gpu_hits = set()
    gpu_counts = {}
    cpu_hits = set(query_ids & target_ids)
    for position, mode in enumerate((1, 2)):
        path = alignments[position]
        verify_external_inputs(provenance, query, target, path)
        matching = alignment_hits(path, query_ids, target_ids, 0.4, mode)
        gpu_hits.update(matching)
        gpu_counts[f"coverage_mode_{mode}"] = len(matching)
        cpu_hits.update(
            alignment_hits(
                reference / f"heldout-homology-cov{mode}.tsv", query_ids, target_ids, 0.4, mode
            )
        )
    indexed = rows(splits / "chain-index.jsonl")
    gpu_clusters = {row["cluster"] for row in indexed if row.get("sequence_id") in gpu_hits}
    baseline = rows(reference / "eligible-chains.jsonl")
    retained, removed = [], []
    for row in baseline:
        if row["cluster"] in gpu_clusters:
            removed.append(
                {**row, "exclusion_reason": "additional_gpu_supervised_homologous_cluster"}
            )
        else:
            retained.append(row)
    temporary = splits / "eligible-chains.hybrid-partial.jsonl"
    with temporary.open("w") as stream:
        for row in retained:
            stream.write(json.dumps(row) + "\n")
    temporary.replace(splits / "eligible-chains.jsonl")
    temporary = splits / "excluded-chains.hybrid-partial.jsonl"
    shutil.copyfile(reference / "excluded-chains.jsonl", temporary)
    with temporary.open("a") as stream:
        for row in removed:
            stream.write(json.dumps(row) + "\n")
    temporary.replace(splits / "excluded-chains.jsonl")
    counts = Counter(row["exclusion_reason"] for row in rows(splits / "excluded-chains.jsonl"))
    counts["eligible"] = len(retained)
    original = json.loads((reference / "decontamination.json").read_text())
    cpu_clusters = {
        row["cluster"]
        for row in rows(reference / "excluded-chains.jsonl")
        if row["exclusion_reason"] == "heldout_pdb_or_homologous_cluster"
    }
    if len(cpu_clusters) != original["excluded_clusters"]:
        raise ValueError("CPU reference cluster accounting requires review")
    report = {
        **original,
        "counts": dict(counts),
        "excluded_clusters": len(cpu_clusters | gpu_clusters),
        "homologous_sequences": len(cpu_hits | gpu_hits),
        "cpu_baseline_homologous_sequences": len(cpu_hits),
        "sequence_search_backend": "mmseqs-cpu-reference-plus-gpu-supervised-monotone-exclusion",
        "policy": (
            "Final eligible chains are a subset of the independently audited CPU baseline. "
            "Remove whole historical clusters touched by any additional valid GPU supervised hit. "
            "Retain all CPU supervised and internal exclusions. No internal GPU rerun is needed "
            "because deleting chains cannot introduce cross-split homology."
        ),
        "gpu_backend_provenance": provenance,
        "gpu_alignment_sha256": {str(path): digest(path) for path in alignments},
        "gpu_matching_sequences_by_coverage": gpu_counts,
        "gpu_matching_sequences": len(gpu_hits),
        "gpu_additional_matching_sequences": len(gpu_hits - cpu_hits),
        "cpu_known_hits_not_returned_by_gpu_retained_as_exclusions": len(cpu_hits - gpu_hits),
        "cpu_baseline_eligible_chains": len(baseline),
        "additional_gpu_excluded_chains": len(removed),
        "additional_gpu_excluded_clusters": len({row["cluster"] for row in removed}),
        "cpu_reference_freeze_sha256": digest(reference / "freeze.json"),
        "cpu_reference": frozen,
        "cpu_implementation_hash_caveat": CODE_HASH_CAVEAT,
        "hybrid_implementation_sha256": digest(Path(__file__)),
        "alignment_validator_implementation_sha256": digest(Path(__file__).with_name("screen.py")),
    }
    (splits / "decontamination.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "finalize"))
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--supervised-alignments", nargs=2, type=Path)
    parser.add_argument("--backend-provenance", type=Path)
    args = parser.parse_args()
    release = data_root(args.data_root) / "releases" / args.release_id
    if args.action == "finalize":
        if not args.supervised_alignments or not args.backend_provenance:
            parser.error("finalize requires --supervised-alignments and --backend-provenance")
        report = finalize(release, args.supervised_alignments, args.backend_provenance)
    else:
        report = freeze(release)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
