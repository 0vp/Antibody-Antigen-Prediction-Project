"""Bind independent PDB scientific, split and packaging proofs before publication."""

import argparse
import json
from pathlib import Path

from data.packaging.validation import assert_audit_pin, file_hash
from data.paths import data_root


def finalize(release):
    science_path = "reports/pdbredo-scientific-audit.json"
    integrity_path = "reports/atomic-pdbredo-integrity.json"
    cross_path = "reports/final-split-lineage-audit.json"
    science = json.loads((release / science_path).read_text())
    integrity = json.loads((release / integrity_path).read_text())
    implementation = Path(__file__).resolve().parents[1] / "preprocessing/validation/pdb_atomic.py"
    if file_hash(implementation) != science["audit_implementation_sha256"]:
        raise ValueError("Independent scientific audit implementation changed")
    cross = json.loads((release / cross_path).read_text())
    processing = json.loads((release / "reports/pdbredo-processing.json").read_text())
    exclusion_path = "reports/pdbredo-exclusion-review.json"
    exclusions = json.loads((release / exclusion_path).read_text())
    if (
        exclusions.get("status") != "passed"
        or exclusions["manifest_sha256"] != file_hash(release / "manifests/pdb_redo.jsonl")
        or exclusions["quarantined_chains"] != processing["excluded_chains"]
        or exclusions["resource_error_exclusions"]
    ):
        raise ValueError("Independent exclusion review is stale, failed or has resource errors")
    if science.get("status") != "passed" or science.get("failures") != []:
        raise ValueError("Independent PDB scientific audit did not pass")
    if integrity.get("status") != "passed" or cross.get("status") not in ("pass", "passed"):
        raise ValueError("Independent PDB integrity or lineage audit did not pass")
    science_pins = {
        "manifests/pdb_redo.jsonl": "manifest_sha256",
        "pdb_redo/splits/eligible-chains.jsonl": "eligible_manifest_sha256",
        "provenance/pdbredo-graph-run.json": "producer_run_sha256",
    }
    for relative, field in science_pins.items():
        assert_audit_pin(release, relative, science[field])
    run = json.loads((release / "provenance/pdbredo-graph-run.json").read_text())
    # The coordinate snapshot is encoded per accepted record; acquisition is separately public.
    manifest = release / "manifests/pdb_redo.jsonl"
    snapshot = None
    with manifest.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["status"] == "complete":
                snapshot = row["coordinate_snapshot"]
                break
    acquisition = release.parents[1] / "raw/pdb_redo" / snapshot / "acquisition.json"
    if file_hash(acquisition) != science["coordinate_acquisition_sha256"]:
        raise ValueError("Scientific acquisition provenance is stale")
    assert_audit_pin(
        release, science["raw_source_inventory_path"], science["raw_source_inventory_sha256"]
    )
    for report in (integrity, cross):
        for relative, expected in report.get("inputs", report.get("artifact_sha256", {})).items():
            assert_audit_pin(release, relative, expected)
    if science["complete_graphs"] != processing["processed_chains"] or (
        science["quarantined_chains"] != processing["excluded_chains"]
        or integrity["records"] != processing["processed_chains"]
        or science["manifest_rows"] != processing["eligible_chains"]
    ):
        raise ValueError("Final independent PDB report counts disagree")
    paths = set(integrity["inputs"]) | set(cross["artifact_sha256"]) | set(science_pins)
    paths.update(
        (
            science_path,
            integrity_path,
            cross_path,
            exclusion_path,
            science["raw_source_inventory_path"],
        )
    )
    report = {
        "status": "passed",
        "records": processing["processed_chains"],
        "excluded_chains": processing["excluded_chains"],
        "eligible_chains": processing["eligible_chains"],
        "inputs": {relative: file_hash(release / relative) for relative in sorted(paths)},
        "checks": {
            "packaging_integrity": integrity["checks"],
            "independent_scientific_report": science_path,
            "independent_split_lineage_report": cross_path,
            "coordinate_acquisition_sha256": science["coordinate_acquisition_sha256"],
            "graph_policy_version": run["graph_policy_version"],
            "scientific_implementation_sha256": science["audit_implementation_sha256"],
        },
        "limitations": [
            "Every source/index and member byte is checked; "
            "atomic physics is independently sampled.",
            "Exact scientific sample denominators are in the independent scientific report.",
            "No model training, SOTA rank or AlphaFold ensemble is certified.",
        ],
    }
    (release / "reports/atomic-pdbredo-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--release-id", default="v0.1.0-draft")
    args = parser.parse_args()
    release = data_root(args.data_root) / "releases" / args.release_id
    print(json.dumps(finalize(release), indent=2))


if __name__ == "__main__":
    main()
