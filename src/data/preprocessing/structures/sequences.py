"""Extract full polymer sequences once for optional frozen model representations."""

import argparse
import csv
import hashlib
import json
import re
import shutil

import gemmi

from data.paths import data_root
from data.preprocessing.sabdab2.sources import source_file
from data.preprocessing.structures.chemistry import column
from data.preprocessing.structures.parse import AA


def full_sequences(block):
    """Use observed author/entity correspondence, not unreliable strand lists."""
    result = {}
    entities = {}
    for entity, text in zip(
        column(block, "_entity_poly.entity_id"),
        column(block, "_entity_poly.pdbx_seq_one_letter_code"),
        strict=True,
    ):
        sequence = "".join(
            AA.get(t[1:-1], "X") if t.startswith("(") else t.upper()
            for t in re.findall(r"\([^)]*\)|[A-Za-z]", text)
        )
        entities[entity] = sequence
    model = column(block, "_atom_site.pdbx_PDB_model_num")
    for chain, entity, position, current_model in zip(
        column(block, "_atom_site.auth_asym_id"),
        column(block, "_atom_site.label_entity_id"),
        column(block, "_atom_site.label_seq_id"),
        model,
        strict=True,
    ):
        if current_model != model[0] or position in (".", "?") or entity not in entities:
            continue
        value = {"entity": entity, "sequence": entities[entity]}
        if chain in result and result[chain] != value:
            raise ValueError(f"Author chain spans multiple polymer entities: {chain}")
        result[chain] = value
    return result


def normalize_metadata(metadata):
    """Add sequence hashes and validated full-sequence inverse residue maps."""
    for chain_id, chain in metadata["chains"].items():
        inverse = [-1] * len(chain["sequence"])
        authors = set()
        for residue_index, residue in enumerate(metadata["residues"]):
            if residue["chain_id"] != chain_id:
                continue
            position = residue["sequence_index"]
            if not 0 <= position < len(inverse) or inverse[position] != -1:
                raise ValueError(f"Invalid/nonunique sequence mapping: {chain_id}:{position}")
            inverse[position] = residue_index
            authors.add(residue["author_chain_id"])
        chain["author_chain_ids"] = sorted(authors)
        chain["sequence_to_residue"] = inverse
        chain["sequence_id"] = hashlib.sha256(chain["sequence"].encode()).hexdigest()
    metadata["sequence_hashes"] = {
        key: value["sequence_id"] for key, value in metadata["chains"].items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    args = parser.parse_args()
    root = data_root(args.data_root)
    raw = root / "raw/sabdab2/0.2.0/extracted/splits_final"
    release = root / "releases" / args.release_id
    # Local import keeps the reusable sequence parser independent of role resolution.
    from data.preprocessing.structures.roles import resolve_roles

    dest = release / "shared/embeddings"
    dest.mkdir(exist_ok=True, parents=True)
    catalog = dest / "sequences.jsonl"
    baseline = dest / "sequences.baseline-6084.jsonl"
    if catalog.exists() and not baseline.exists():
        shutil.copyfile(catalog, baseline)
    unique = (
        {record["sequence_id"]: record for line in baseline.open() if (record := json.loads(line))}
        if baseline.exists()
        else {}
    )
    baseline_ids = set(unique)
    links = []
    failures = []
    with (raw / "abag_split.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if "PROTEIN" in r["agtypes"].split("/")]
    records = {
        record["example_id"]: record
        for line in (release / "manifests/sabdab2.jsonl").open()
        if (record := json.loads(line))
    }
    if set(records) != {row["INSTANCE"] for row in rows}:
        raise ValueError("Complete processing manifest required before exporting sequence links")
    for index, row in enumerate(rows, 1):
        record = records[row["INSTANCE"]]
        if record["status"] != "complete":
            failures.append({"example_id": row["INSTANCE"], "reason": record["reason"]})
            continue
        block = gemmi.cif.read_file(str(source_file(raw, row["INSTANCE"]))).sole_block()
        roles, resolution = resolve_roles(block, row)
        by_chain = full_sequences(block)
        for role, chains in roles.items():
            metadata = json.loads((release / record["artifact_dir"] / f"{role}.json").read_text())
            normalize_metadata(metadata)
            actual = {residue["author_chain_id"] for residue in metadata["residues"]}
            if actual != set(chains):
                raise ValueError(f"Graph/sequence chain mismatch: {row['INSTANCE']}:{role}")
            for label_chain, meta in metadata["chains"].items():
                chain = meta["author_chain_id"]
                sequence = by_chain[chain]["sequence"]
                if any(
                    by_chain[author]["sequence"] != meta["sequence"]
                    for author in meta["author_chain_ids"]
                ):
                    raise ValueError(f"Graph/full sequence mismatch: {row['INSTANCE']}:{chain}")
                digest = hashlib.sha256(sequence.encode()).hexdigest()
                unique[digest] = {
                    "sequence_id": digest,
                    "sequence": sequence,
                    "length": len(sequence),
                }
                ambiguous = [
                    group
                    for group in resolution["ambiguous_identical_chain_sets"]
                    if set(meta["author_chain_ids"]) & set(group["actual"])
                ]
                annotated = (
                    ambiguous[0]["annotated"]
                    if ambiguous
                    else [
                        name
                        for name, target in resolution["aliases"].items()
                        if target in meta["author_chain_ids"]
                    ]
                )
                links.append(
                    {
                        "example_id": row["INSTANCE"],
                        "author_chain_id": chain,
                        "author_chain_ids": meta["author_chain_ids"],
                        "label_chain_id": label_chain,
                        "role": role,
                        "sequence_id": digest,
                        "annotated_chain_ids": sorted(annotated),
                        "chain_alias_unique": not ambiguous,
                        "ambiguous_chain_sets": resolution["ambiguous_identical_chain_sets"],
                    }
                )
        if index % 500 == 0:
            print(index, "structures", len(unique), "sequences", flush=True)
    with catalog.with_suffix(".partial").open("w") as f:
        for value in sorted(unique.values(), key=lambda v: v["sequence_id"]):
            f.write(json.dumps(value) + "\n")
    catalog.with_suffix(".partial").replace(catalog)
    with (dest / "sequence_links.partial").open("w") as f:
        for value in links:
            f.write(json.dumps(value) + "\n")
    (dest / "sequence_links.partial").replace(dest / "sequence_links.jsonl")
    report = {
        "baseline_catalog": baseline.relative_to(release).as_posix() if baseline.exists() else None,
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest()
        if baseline.exists()
        else None,
        "baseline_count": len(baseline_ids),
        "catalog_count": len(unique),
        "link_count": len(links),
        "linked_examples": len({link["example_id"] for link in links}),
        "added_sequence_ids": sorted(set(unique) - baseline_ids),
        "excluded_examples": failures,
    }
    (release / "reports/sequence-links.json").write_text(json.dumps(report, indent=2) + "\n")
    (dest / "sequences.supplement.jsonl").write_text(
        "".join(json.dumps(unique[key]) + "\n" for key in report["added_sequence_ids"])
    )
    print(
        json.dumps({key: value for key, value in report.items() if key != "excluded_examples"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
