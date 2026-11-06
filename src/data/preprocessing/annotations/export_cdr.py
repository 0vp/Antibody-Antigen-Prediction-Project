"""Export optional IMGT CDR masks without inferring ambiguous sequence correspondences."""

import argparse
import csv
import hashlib
import json

from data.paths import data_root
from data.preprocessing.annotations.cdr import cdr_annotations
from data.preprocessing.sabdab2.pipeline import write_npz
from data.preprocessing.sabdab2.sources import source_file
from data.preprocessing.structures.parse import read_block
from data.preprocessing.structures.roles import resolve_roles
from data.preprocessing.structures.sequences import normalize_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    raw = root / "raw/sabdab2/0.2.0/extracted/splits_final"
    with (raw / "abag_split.csv").open() as stream:
        source = {row["INSTANCE"]: row for row in csv.DictReader(stream)}
    path = release / "manifests/sabdab2.jsonl"
    records = [json.loads(line) for line in path.open()]
    if len(records) != 6155:
        raise ValueError("Processing must finish first")
    known = total = 0
    for index, record in enumerate(records, 1):
        if record["status"] != "complete":
            continue
        row = source[record["example_id"]]
        roles, resolution = resolve_roles(read_block(source_file(raw, record["example_id"])), row)
        record["role_resolution"] = resolution
        directory = release / record["artifact_dir"]
        for name in ["antibody.json", "antigen.json"]:
            metadata = json.loads((directory / name).read_text())
            role = name.removesuffix(".json")
            if {residue["author_chain_id"] for residue in metadata["residues"]} != set(roles[role]):
                raise ValueError(f"Graph/resolver chain mismatch: {record['example_id']}:{role}")
            normalize_metadata(metadata)
            (directory / name).write_text(json.dumps(metadata) + "\n")
            record["files"][name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        partner = json.loads((directory / "antibody.json").read_text())
        remapped = dict(row)
        ambiguous = {
            name
            for group in resolution["ambiguous_identical_chain_sets"]
            if group["role"] == "antibody"
            for name in group["annotated"]
        }
        for role in ["H", "L"]:
            annotated = row[role + "chain"]
            remapped[role + "chain"] = (
                "+" if annotated in ambiguous else resolution["aliases"].get(annotated, annotated)
            )
        arrays, status = cdr_annotations(partner, remapped)
        if ambiguous:
            status["ambiguous_antibody_chain_set"] = sorted(ambiguous)
        write_npz(directory / "cdr.npz", arrays)
        (directory / "cdr.json").write_text(
            json.dumps(
                {
                    "scheme": "IMGT",
                    "regions": {
                        "0": "framework",
                        "1": "HCDR1",
                        "2": "HCDR2",
                        "3": "HCDR3",
                        "4": "LCDR1",
                        "5": "LCDR2",
                        "6": "LCDR3",
                        "-1": "unknown",
                    },
                    "mapping": status,
                }
            )
            + "\n"
        )
        for name in ["cdr.npz", "cdr.json"]:
            record["files"][name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        (directory / "complete.json").write_text(json.dumps(record) + "\n")
        known += int(arrays["cdr_mapping_known"].sum())
        total += len(arrays["cdr_mapping_known"])
        if index % 250 == 0:
            print(index, "example mappings exported", flush=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in records))
    temporary.replace(path)
    (release / "reports/cdr-mapping.json").write_text(
        json.dumps(
            {"known_residues": known, "total_residues": total, "unknown_residues": total - known},
            indent=2,
        )
        + "\n"
    )
    print("CDR mapping:", known, "/", total, flush=True)


if __name__ == "__main__":
    main()
