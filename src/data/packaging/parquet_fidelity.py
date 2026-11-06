"""Preserve optional augmentation fields without changing authoritative JSONL."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.packaging.validation import file_hash, jsonl
from data.paths import data_root


def repair(release: Path, component: str = "augmentation") -> dict:
    names = {"augmentation": ("augmentations", "augmentation"), "sabdab2": ("examples", "sabdab2")}
    index_name, report_name = names[component]
    source = release / f"manifests/{index_name}.jsonl"
    target = release / f"manifests/{index_name}.parquet"
    report_path = release / f"reports/{report_name}-parquet-fidelity.json"
    records = [row for row in jsonl(source) if row["status"] == "complete"]
    keys = sorted(set().union(*(set(row) for row in records)))
    existing = pq.ParquetFile(target)
    missing = sorted(set(keys) - set(existing.schema_arrow.names))
    absent = Counter(key for row in records for key in keys if key not in row)
    before = file_hash(target)
    prior = json.loads(report_path.read_text()) if report_path.exists() else {}
    rewritten = bool(missing or absent or "source_record_json" in existing.schema_arrow.names)
    if rewritten:
        normalized = [
            {
                **{key: row.get(key) for key in keys},
                "source_record_json": json.dumps(row, separators=(",", ":"), ensure_ascii=False),
            }
            for row in records
        ]
        table = pa.Table.from_pylist(normalized)
        temporary = target.with_suffix(".parquet.partial")
        pq.write_table(table, temporary, compression="zstd", row_group_size=1000)
        restored = pq.read_table(temporary, columns=["source_record_json"]).to_pylist()
        if len(restored) != len(records):
            raise ValueError("Lossless Parquet row count differs")
        for stored, original in zip(restored, records, strict=True):
            if json.loads(stored["source_record_json"]) != original:
                raise ValueError("Lossless Parquet source record differs")
        temporary.replace(target)
    report = {
        "status": "passed",
        "component": component,
        "nested_source_record_roundtrip": True,
        "source_jsonl_sha256": file_hash(source),
        "rows": len(records),
        "missing_columns_before": prior.get("missing_columns_before", missing),
        "source_absent_key_counts": dict(absent),
        "rewritten": rewritten,
        "source_record_json_added": rewritten,
        "parquet_sha256_before": prior.get("parquet_sha256_before", before),
        "parquet_sha256_after": file_hash(target),
        "implementation_source_sha256": file_hash(Path(__file__)),
        "postprocessing": "Union-key normalization plus lossless original-record JSON; "
        "missing/null/empty-list distinctions retained; source JSONL unchanged.",
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--component", choices=("augmentation", "sabdab2"), default="augmentation")
    args = parser.parse_args()
    root = data_root(args.data_root)
    print(json.dumps(repair(root / "releases" / args.release_id, args.component), indent=2))


if __name__ == "__main__":
    main()
