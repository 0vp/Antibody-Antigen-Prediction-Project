"""Assemble a release gate from independent audits of the exact selected components."""

import argparse
import json
from datetime import UTC, datetime

from data.packaging.augmentation import validate_packaging_gate
from data.packaging.export import COMPONENTS, collect
from data.packaging.validation import INDEX_PATHS, file_hash
from data.paths import data_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--components", nargs="+", choices=COMPONENTS, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    _, counts, _ = collect(release, args.components)
    checks = {}
    if "sabdab2" in counts:
        path = "reports/atomic-supervised-audit.json"
        report = json.loads((release / path).read_text())
        if report.get("status") != "passed" or report["manifest_sha256"] != file_hash(
            release / INDEX_PATHS["sabdab2"]
        ):
            raise ValueError("Independent supervised audit is stale or failed")
        checks["sabdab2"] = {
            "status": "passed",
            "report": path,
            "sha256": file_hash(release / path),
        }
    if "embeddings" in counts:
        path = "reports/embedding-validation.json"
        report = json.loads((release / path).read_text())
        if (
            report.get("status") != "passed"
            or report["sequences"] != counts["embeddings"]["records"]
        ):
            raise ValueError("Frozen embedding validation is stale or failed")
        previous = root / "exports/v0.1.0-supervised/manifests/export-files.json"
        baseline = {row["path"]: row["sha256"] for row in json.loads(previous.read_text())}
        for relative in (
            INDEX_PATHS["embeddings"],
            "manifests/embedding-shards.json",
            "shared/embeddings/esm2-650m/model.json",
        ):
            if file_hash(release / relative) != baseline[relative]:
                raise ValueError(
                    "Embedding inputs differ from the independently verified published baseline"
                )
        checks["embeddings"] = {
            "status": "passed",
            "report": path,
            "sha256": file_hash(release / path),
            "source_tag": "v0.1.0-supervised",
        }
    if "augmentation" in counts:
        report = validate_packaging_gate(release)
        if report["records"] != counts["augmentation"]["records"]:
            raise ValueError("Augmentation independent audit count differs")
        checks["augmentation"] = {
            "status": "passed",
            "scientific_report": "reports/augmentation-scientific-audit.json",
            "scientific_sha256": file_hash(release / "reports/augmentation-scientific-audit.json"),
            "packaging_report": "reports/augmentation-packaging-audit.json",
            "packaging_sha256": file_hash(release / "reports/augmentation-packaging-audit.json"),
        }
    if "pdb_redo" in counts:
        path = "reports/atomic-pdbredo-audit.json"
        report = json.loads((release / path).read_text())
        if report.get("status") != "passed" or report["inputs"][
            INDEX_PATHS["pdb_redo"]
        ] != file_hash(release / INDEX_PATHS["pdb_redo"]):
            raise ValueError("Independent pretraining audit is stale or failed")
        checks["pdb_redo"] = {
            "status": "passed",
            "report": path,
            "sha256": file_hash(release / path),
        }
    report = {
        "status": "passed",
        "generated_at": datetime.now(UTC).isoformat(),
        "component_counts": {name: item["records"] for name, item in counts.items()},
        "manifest_sha256": {
            INDEX_PATHS[name]: file_hash(release / INDEX_PATHS[name]) for name in counts
        },
        "checks": checks,
        "limitations": [
            "No achieved SOTA model performance or trained model is certified.",
            "Augmentation geometry/contact/clash replay is exhaustive over accepted views; "
            "independent SASA recomputation is sampled (64 views).",
            "Observed-label masks remain operational uncertainty views, including the documented "
            "terminal-coverage limitation.",
            "No surface point cloud, AlphaFold prediction, energy-ranked or thermodynamic "
            "ensemble is provided.",
        ],
    }
    if args.write:
        (release / "reports/atomic-validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
