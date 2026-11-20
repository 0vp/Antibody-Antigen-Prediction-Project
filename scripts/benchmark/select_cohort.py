"""Select a deterministic human-protein comparison cohort from canonical SAbDab2 rows."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("sifts", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.examples.read_text().splitlines()]
    keys = {(r["pdb_id"][-4:], c) for r in rows for c in r["antigen_chains"]}
    species = defaultdict(set)
    with gzip.open(args.sifts, "rt") as stream:
        next(stream)
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["PDB"], row["CHAIN"]
            if key in keys:
                species[key].add(row["TAX_ID"])
    selected = {}
    used_pdb = set()
    for split, limit in (("test", 48), ("validation", 24), ("train", 96)):
        selected[split] = []
        for r in sorted(rows, key=lambda r: hashlib.sha256(r["example_id"].encode()).digest()):
            if r["split"] != split or r["status"] != "complete" or r["pdb_id"] in used_pdb:
                continue
            if r["method"] != "XRAY" or float(r["resolution"] or 99) > 3:
                continue
            if len(r["antibody_chains"]) != 2 or len(r["antigen_chains"]) != 1:
                continue
            if r["antigen_residues"] > 400 or species[r["pdb_id"][-4:], r["antigen_chains"][0]] != {
                "9606"
            }:
                continue
            selected[split].append(r["example_id"])
            used_pdb.add(r["pdb_id"])
            if len(selected[split]) == limit:
                break
    result = {
        "ids": selected,
        "taxonomy_sha256": hashlib.sha256(args.sifts.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(args.examples.read_bytes()).hexdigest(),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print({key: len(ids) for key, ids in selected.items()})


if __name__ == "__main__":
    main()
