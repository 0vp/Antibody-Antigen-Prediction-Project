"""Metadata-only temporal SAbDab2 cohort and numbered-coordinate validation.

This scaffold does not create labels, embeddings or model predictions. SAbDab2
provides IMGT-numbered mmCIF, not the legacy Chothia-numbered PDB format. Its
antibody-instance records preserve a curated H/L pairing and antigen bindings.
Release dates are taken from RCSB accession metadata, not SAbDab2's date fields.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1
import requests


SABDAB = "https://sabdab.opig.stats.ox.ac.uk"
IMGT_CDR_RANGES = ((27, 38), (56, 65), (105, 117))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def short_pdb(identifier: str) -> str:
    value = identifier.lower().removeprefix("pdb_0000")
    if len(value) != 4 or not value.isalnum():
        raise ValueError(f"Unsupported PDB accession: {identifier}")
    return value


def cdr_numbering(instance: dict, partner: str) -> list[tuple[int, str, str]]:
    """Official IMGT residue keys, including insertion codes, in sequence order."""
    segment = instance[f"{partner}_like_segment"]
    if segment is None or segment.get("error"):
        raise ValueError("Missing or erroneous official variable-domain numbering")
    regions = []
    for lower, upper in IMGT_CDR_RANGES:
        region = [(int(key[0]), key[1].strip(), amino_acid)
                  for key, amino_acid in segment["numbering"]
                  if lower <= key[0] <= upper and amino_acid != "-"]
        regions.append(region)
    for index, region in enumerate(regions, 1):
        if "".join(item[2] for item in region) != segment[f"cdr{index}"]:
            raise ValueError("IMGT range disagrees with official CDR sequence")
    return [item for region in regions for item in region]


def validate_numbered_structure(path: Path, row: dict, instance: dict) -> dict:
    """Check selected chain identities and all CDR coordinates, without labels."""
    model = MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True).get_structure("pair", path)[0]
    expected = {row["Hchain"], row["Lchain"], row["antigen_chain"]}
    if not expected <= {chain.id for chain in model}:
        raise ValueError("Requested curated H/L/antigen chains are not all present")
    result = {}
    for partner, chain_key in (("heavy", "Hchain"), ("light", "Lchain")):
        chain = model[row[chain_key]]
        official = instance[f"{partner}_like_segment"]
        if official["sabdab_auth_asym_id"] != chain.id:
            raise ValueError("Structure chain differs from the official paired instance")
        keys = cdr_numbering(instance, partner)
        for number, insertion, amino_acid in keys:
            key = (" ", number, insertion or " ")
            if key not in chain or "CA" not in chain[key]:
                raise ValueError(f"Unresolved CDR CA: {chain.id}/{number}{insertion}")
            if seq1(chain[key].resname) != amino_acid:
                raise ValueError("CDR amino acid differs from official numbering")
        result[partner] = {"chain": chain.id, "cdr_residues": len(keys),
                           "all_cdr_ca_resolved_and_matching": True}
    result["antigen"] = {"chain": row["antigen_chain"],
                          "observed_canonical_ca_residues": sum(
                              residue.id[0] == " " and "CA" in residue
                              and seq1(residue.resname) in "ACDEFGHIKLMNPQRSTVWY"
                              for residue in model[row["antigen_chain"]])}
    return result


def download_structure(row: dict, raw: Path) -> dict:
    """Retrieve one official paired-instance crop; no guessed chain pairing."""
    destination = raw/"structures"/(row["INSTANCE"]+".cif")
    receipt = destination.with_suffix(".receipt.json")
    if destination.exists():
        if not receipt.exists():
            raise ValueError("Existing structure has no acquisition receipt")
        record = json.loads(receipt.read_text())
        if digest(destination) != record["sha256"]:
            raise ValueError("Existing structure differs from its acquisition receipt")
        return record
    body = {"structures": [{"pdb_id": row["PDB"], "full_structure": False,
                             "antibody_instances": [{"heavy_chain": row["Hchain"],
                                                      "light_chain": row["Lchain"],
                                                      "include_antigen": True}]}]}
    url = SABDAB+"/api/download/structures"
    for attempt in range(3):
        try:
            response = requests.post(url, json=body, headers={"Accept": "chemical/x-mmcif"}, timeout=90)
            response.raise_for_status()
            if not response.headers.get("Content-Type", "").startswith("chemical/x-mmcif"):
                raise ValueError("Official download did not return a single mmCIF")
            if not response.content.lstrip().startswith(b"data_"):
                raise ValueError("Downloaded structure does not contain mmCIF data")
            break
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt+1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(response.content)
    record = {"instance": row["INSTANCE"], "path": str(destination), "sha256": digest(destination),
              "stored_bytes": len(response.content), "url": url, "request_body": body,
              "stored_encoding": "mmCIF text after requests HTTP gzip decoding",
              "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
              "response_headers": {key: response.headers[key] for key in
                                   ("Content-Type", "Content-Length", "Content-Disposition", "Content-Encoding",
                                    "Last-Modified", "ETag", "Date") if key in response.headers}}
    receipt.write_text(json.dumps(record, indent=2), encoding="utf8")
    return record


def prepare_metadata(raw: Path, asep_groups: Path, output: Path,
                     min_deposit="2024-01-01", min_release="2025-01-01",
                     max_resolution=3.5, unique_antibody=True) -> dict:
    rows = list(csv.DictReader((raw/"sabdab2_all_summary.csv").open(encoding="utf8", newline="")))
    excluded_pdbs = {identifier[:4].lower() for identifier in json.loads(asep_groups.read_text())["groups"]}
    api_paths = sorted(raw.glob("fab_protein_xray_2024plus_api*.json"))
    instances = {}
    for path in api_paths:
        for instance in json.loads(path.read_text())["results"]:
            instances[instance["id"]] = instance
    stage = {"all_summary_rows": len(rows)}
    candidates = [row for row in rows if row["date"].replace("/", "-") >= min_deposit
                  and short_pdb(row["PDB"]) not in excluded_pdbs
                  and row["type"] == "FAB" and row["method"] == "XRAY"
                  and row["resolution"] and float(row["resolution"]) <= max_resolution
                  and row["Hchain"] and row["Lchain"] and row["Hchain"] != row["Lchain"]
                  and row["antigen_type"] == "PROTEIN" and row["antigen_chain"]
                  and "|" not in row["antigen_chain"]
                  and row["antigen_chain"] not in (row["Hchain"], row["Lchain"])
                  and not row["chainsharing_construct"] and not row["non_chainsharing_construct"]]
    stage["summary_quality_eligible_rows"] = len(candidates)
    resolved = []
    for row in candidates:
        if row["INSTANCE"] not in instances:
            raise ValueError("Missing official antibody-instance metadata")
        instance = instances[row["INSTANCE"]]
        if not instance["all_cdr_coords_resolved"]:
            continue
        antigen_id = row["PDB"]+"-"+row["antigen_chain"]
        if {binding["antigen_instance_id"] for binding in instance["antigen_bindings"]} != {antigen_id}:
            raise ValueError("Summary antigen differs from official instance bindings")
        for partner, key in (("heavy", "Hchain"), ("light", "Lchain")):
            if instance[f"{partner}_like_segment"]["sabdab_auth_asym_id"] != row[key]:
                raise ValueError("Summary chain differs from official paired instance")
            cdr_numbering(instance, partner)
        resolved.append(row)
    stage["official_all_cdr_resolved_rows"] = len(resolved)
    stage["official_all_cdr_resolved_unique_pdbs"] = len({row["PDB"] for row in resolved})
    fresh = []
    rcsb_paths = []
    for row in resolved:
        path = raw/"rcsb_entries"/(short_pdb(row["PDB"])+".json")
        metadata = json.loads(path.read_text())
        release = metadata["rcsb_accession_info"]["initial_release_date"][:10]
        rcsb_paths.append(path)
        if release >= min_release:
            fresh.append({**row, "rcsb_initial_release_date": release,
                          "rcsb_deposit_date": metadata["rcsb_accession_info"]["deposit_date"][:10]})
    stage["released_after_cutoff_rows"] = len(fresh)
    by_pdb = {}
    for row in sorted(fresh, key=lambda item: item["INSTANCE"]):
        by_pdb.setdefault(row["PDB"], row)
    stage["one_per_pdb"] = len(by_pdb)
    selected, seen_antibodies = [], set()
    for row in by_pdb.values():
        if unique_antibody and row["SABDAB_ID"] in seen_antibodies:
            continue
        seen_antibodies.add(row["SABDAB_ID"])
        selected.append(row)
    stage["selected_complexes"] = len(selected)
    source_paths = [raw/"sabdab2_all_summary.csv", raw/"openapi.json", asep_groups, *api_paths, *set(rcsb_paths)]
    result = {"prepared_at_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": "Label-blind metadata-only temporal candidate cohort; not yet a processed evaluation dataset",
              "policy": {"minimum_pdb_deposition_date": min_deposit, "minimum_rcsb_initial_release_date": min_release,
                         "method": "XRAY", "maximum_resolution_angstrom": max_resolution,
                         "antibody": "Paired FAB H/L from the same official INSTANCE; no constructs; all CDR coordinates resolved",
                         "antigen": "Exactly one PROTEIN binding chain from that same INSTANCE",
                         "exclude": "All PDB accessions in the complete 1723-complex AsEP cache",
                         "representatives": "Lexicographically first eligible INSTANCE per PDB, then first per SABDAB_ID" if unique_antibody else "Lexicographically first eligible INSTANCE per PDB",
                         "selection_uses_model_predictions_or_contact_labels": False},
              "counts": stage, "selected": selected,
              "source_urls": {"summary": SABDAB+"/api/download/all-summary", "schema": SABDAB+"/api/openapi.json",
                              "instances": SABDAB+"/api/antibody-instances", "structure_download": SABDAB+"/api/download/structures",
                              "rcsb_dates": "https://data.rcsb.org/rest/v1/core/entry/{pdb}"},
              "source_sha256": {str(path): digest(path) for path in sorted(set(source_paths))},
              "limitations": ["Coordinates, residue mapping, antigen completeness and partner-only SASA still require processing/validation before evaluation.",
                              "Temporal PDB exclusion does not exclude identical or homologous antigens or antibodies already present in AsEP.",
                              "SAbDab2 supplies IMGT-numbered mmCIF; existing AsEP labels use an ABM definition on legacy numbering. Harmonize CDR/label conventions for a comparable future experiment.",
                              "Use only the selected antigen's atoms for antigen SASA; compute visibility with all atoms of the selected H/L pair before masking to CDRs.",
                              "Cross-partner distances may construct supervised labels only, never input features, sampling or eligibility after cohort freezing.",
                              "The fresh cohort must remain untouched during subsequent architecture tuning; use fresh development data separately."]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/sabdab_temporal"))
    parser.add_argument("--asep-groups", type=Path, default=Path("results/asep_sequence_groups.json"))
    parser.add_argument("--output", type=Path, default=Path("results/sabdab_temporal_candidates.json"))
    parser.add_argument("--min-deposit", default="2024-01-01")
    parser.add_argument("--min-release", default="2025-01-01")
    parser.add_argument("--max-resolution", type=float, default=3.5)
    parser.add_argument("--keep-repeated-antibodies", action="store_true")
    args = parser.parse_args()
    result = prepare_metadata(args.raw, args.asep_groups, args.output, args.min_deposit,
                              args.min_release, args.max_resolution, not args.keep_repeated_antibodies)
    print(json.dumps(result["counts"], indent=2))
