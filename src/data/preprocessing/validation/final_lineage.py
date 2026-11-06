"""Final metadata-only split and lineage proof for the four release components.

No graph tensors or shard payloads are scanned here. Physical and packaging audits
are independent; this report binds the exact indices and composes their frozen
membership and identity guarantees.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from data.paths import data_root

CORE = ("chain_id", "pdb_id", "author_chain_id", "cluster", "source_split", "sequence_id", "length")
SPLITS = ("train", "validation", "test")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def chain_id(row):
    return row["pdb_id"] + ":" + row["author_chain_id"]


def core(row):
    return tuple(row.get(key) for key in CORE)


def split(source):
    return {"val": "validation"}.get(source, source)


def no_overlaps(groups, label):
    counts = {}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
            count = len(groups[left] & groups[right])
            counts[left + "-" + right] = count
            require(count == 0, label + " overlap: " + left + "/" + right)
    return counts


def audit(root, release_id):
    release = root / "releases" / release_id
    pins = set()

    def path(name):
        pins.add(name)
        return release / name

    source_csv = root / "raw/sabdab2/0.2.0/extracted/splits_final/abag_split.csv"
    with source_csv.open(newline="") as stream:
        source = {
            row["INSTANCE"]: row
            for row in csv.DictReader(stream)
            if "PROTEIN" in row["agtypes"].split("/")
        }
    require(len(source) == 6155, "Supervised original protein membership changed")
    ids = {
        name: set(path(f"sabdab2/splits/{name}.txt").read_text().splitlines()) for name in SPLITS
    }
    require(sum(map(len, ids.values())) == len(source), "Supervised split count mismatch")
    require(set.union(*ids.values()) == set(source), "Source IDs missing from frozen splits")
    no_overlaps(ids, "Supervised example")
    require(
        ids["test"] == {key for key, row in source.items() if row["ab_ag_split"] == "test"},
        "Official supervised test membership changed",
    )
    allocation = {key: name for name, members in ids.items() for key in members}
    groups = {name: set() for name in SPLITS}
    pdbs = {name: set() for name in SPLITS}
    for key, row in source.items():
        groups[allocation[key]].add(row["ab_ag_cluster"])
        pdbs[allocation[key]].add(row["PDB_ID"][-4:].lower())
    group_overlaps = no_overlaps(groups, "Supervised release group")
    pdb_overlaps = {
        left + "-" + right: sorted(pdbs[left] & pdbs[right])
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    }
    require(
        pdb_overlaps
        == {"train-validation": ["6itc", "8ya0"], "train-test": [], "validation-test": []},
        "Frozen source deposition overlap pattern changed",
    )

    canonical_path = path("manifests/examples.jsonl")
    canonical_rows = list(read(canonical_path))
    canonical = {row["example_id"]: row for row in canonical_rows}
    require(len(canonical) == len(canonical_rows) == 6150, "Canonical index uniqueness/count")
    quarantined = list(read(path("reports/exclusions.jsonl")))
    quarantine_ids = {row["example_id"] for row in quarantined}
    require(len(quarantine_ids) == len(quarantined) == 5, "Canonical quarantine accounting")
    require(not (set(canonical) & quarantine_ids), "Canonical/quarantine overlap")
    require(set(canonical) | quarantine_ids == set(source), "Canonical source partition incomplete")
    for record in [*canonical_rows, *quarantined]:
        key = record["example_id"]
        require(record["split"] == allocation[key], "Canonical split metadata differs")
        require(record["group_id"] == source[key]["ab_ag_cluster"], "Canonical group differs")
    for record in canonical_rows:
        key = record["example_id"]
        require(
            record["parent_id"] == key and record["source_kind"] == "observed",
            "Canonical observation ancestry",
        )
        require(record["status"] == "complete", "Noncomplete canonical published record")
        require(
            record["source_split"] == source[key]["ab_ag_split"], "Changed official source split"
        )
        require(record["pdb_id"] == source[key]["PDB_ID"], "Changed canonical PDB identity")

    catalog = {}
    for row in read(path("shared/embeddings/sequences.jsonl")):
        key = row["sequence_id"]
        require(key not in catalog, "Duplicate sequence catalog ID")
        require(
            hashlib.sha256(row["sequence"].encode()).hexdigest() == key, "Sequence ID/hash mismatch"
        )
        require(len(row["sequence"]) == row["length"], "Catalog length mismatch")
        catalog[key] = row["sequence"]
    links = list(read(path("shared/embeddings/sequence_links.jsonl")))
    sequence_sets = {name: set() for name in SPLITS}
    linked_roles = defaultdict(set)
    for link in links:
        key, seqid, role = link["example_id"], link["sequence_id"], link["role"]
        require(key in canonical and seqid in catalog, "Invalid graph/sequence link")
        require(role in ("antibody", "antigen"), "Unknown linked partner role")
        authors = set(link.get("author_chain_ids", [link["author_chain_id"]]))
        require(authors <= set(canonical[key][role + "_chains"]), "Sequence chain role mismatch")
        linked_roles[key].add(role)
        sequence_sets[canonical[key]["split"]].add(seqid)
    require(set(linked_roles) == set(canonical), "Canonical sequence-link coverage incomplete")
    require(
        all(value == {"antibody", "antigen"} for value in linked_roles.values()),
        "Missing partner sequence links",
    )
    shared_depositions = []
    shared_ids = set(pdb_overlaps["train-validation"])
    for record in canonical_rows:
        pdb = record["pdb_id"][-4:].lower()
        if pdb not in shared_ids:
            continue
        example_links = [value for value in links if value["example_id"] == record["example_id"]]
        shared_depositions.append(
            {
                "pdb_id": pdb,
                "example_id": record["example_id"],
                "split": record["split"],
                "release_group": record["group_id"],
                "antibody_cluster": source[record["example_id"]]["ab_cluster"],
                "antigen_cluster": source[record["example_id"]]["agclusters"],
                "antigen_entity": (
                    "Protein translocase subunit SecA"
                    if record["antigen_chains"] == ["A"]
                    else "Protein translocase subunit SecE"
                ),
                "primary_source": "https://www.rcsb.org/structure/" + pdb.upper(),
                "chains": [
                    {
                        "role": value["role"],
                        "label_chain_id": value["label_chain_id"],
                        "author_chain_ids": value.get(
                            "author_chain_ids", [value["author_chain_id"]]
                        ),
                        "sequence_id": value["sequence_id"],
                        "length": len(catalog[value["sequence_id"]]),
                    }
                    for value in example_links
                ],
            }
        )
    shared_depositions.sort(key=lambda value: value["example_id"])
    sensitivity_exclusions = sorted(
        row["example_id"] for row in shared_depositions if row["split"] == "validation"
    )
    require(
        len(shared_depositions) == 4 and len(sensitivity_exclusions) == 2,
        "Shared deposition context count changed",
    )
    canonical_sequence_overlaps = no_overlaps(sequence_sets, "Canonical full-chain sequence")
    heldout_sequences = sequence_sets["validation"] | sequence_sets["test"]
    heldout_pdbs = pdbs["validation"] | pdbs["test"]

    embeddings = {}
    for row in read(path("shared/embeddings/index.jsonl")):
        key = row["sequence_id"]
        require(key not in embeddings, "Duplicate embedding sequence ID")
        require(
            key in catalog and row["length"] == len(catalog[key]),
            "Embedding sequence/length mismatch",
        )
        require(
            row["dimension"] == 1280 and row["model"] == "facebook/esm2_t33_650M_UR50D",
            "Embedding model contract changed",
        )
        embeddings[key] = row
    require(set(embeddings) == set(catalog), "Full supervised embedding coverage incomplete")

    augmentation_rows = list(read(path("manifests/augmentations.jsonl")))
    require(len(augmentation_rows) == 9318, "Augmentation complete target membership")
    require(
        len({row["example_id"] for row in augmentation_rows}) == len(augmentation_rows),
        "Duplicate augmentation IDs",
    )
    augmentation_roles = defaultdict(set)
    augmentation_counts = Counter()
    augmentation_parent_ids = set()
    for row in augmentation_rows:
        key = row["parent_id"]
        require(
            key in canonical and canonical[key]["split"] == row["split"] == "train",
            "Augmentation heldout or unknown lineage",
        )
        require(row["source_kind"] == "augmented", "Wrong derived observation kind")
        role = row["variant_role"]
        require(role in ("antibody", "antigen"), "Unknown augmentation role")
        require(
            row["example_id"] == key + "::sidechain-chi1-v1::" + role,
            "Augmentation logical identity changed",
        )
        require(role not in augmentation_roles[key], "Duplicate augmentation role")
        augmentation_roles[key].add(role)
        require(row["status"] in ("complete", "excluded"), "Unfinished augmentation row")
        augmentation_counts[row["status"]] += 1
        if row["status"] == "complete":
            augmentation_parent_ids.add(key)
            require(row["embedding_parent_id"] == key, "Changed embedding ancestry")
            require(
                row["group_id"] == canonical[key]["group_id"], "Changed augmentation sequence group"
            )
            require(
                row["source_sha256"] == canonical[key]["source_sha256"],
                "Changed augmentation source",
            )
            changed = {role, role + "_metadata"}
            for artifact, reference in canonical[key]["artifacts"].items():
                if artifact not in changed:
                    require(
                        row["artifacts"][artifact] == reference,
                        "Changed inherited canonical artifact",
                    )
        else:
            require(bool(row.get("reason")), "Missing augmentation exclusion reason")
    training_parents = {key for key, row in canonical.items() if row["split"] == "train"}
    require(
        set(augmentation_roles) == training_parents and len(training_parents) == 4659,
        "Augmentation parent target coverage changed",
    )
    require(
        all(value == {"antibody", "antigen"} for value in augmentation_roles.values()),
        "Augmentation two-role accounting incomplete",
    )
    augmentation_audit = json.loads(path("reports/augmentation-scientific-audit.json").read_text())
    require(augmentation_audit["status"] == "pass", "Augmentation science gate not passed")
    require(
        augmentation_audit["augmentation_manifest_sha256"]
        == sha(release / "manifests/augmentations.jsonl"),
        "Stale augmentation science manifest pin",
    )
    require(augmentation_audit["parent_manifest_sha256"] == sha(canonical_path), "Stale parent pin")
    require(
        augmentation_audit["training_ids_sha256"] == sha(release / "sabdab2/splits/train.txt"),
        "Stale augmentation training pin",
    )
    require(
        augmentation_audit["accepted_views"] == augmentation_counts["complete"],
        "Augmentation accepted count/science mismatch",
    )
    for name, expected in augmentation_audit["artifact_sha256"].items():
        require(sha(path(name)) == expected, "Changed augmentation science input: " + name)

    index_path = path("pdb_redo/splits/chain-index.jsonl")
    old_audit = json.loads(path("reports/pdbredo-index-audit.json").read_text())
    require(
        old_audit["status"] == "pass" and sha(index_path) == old_audit["index_sha256"],
        "Historical full index changed since independent reconciliation",
    )
    index = {}
    index_status = Counter()
    original_clusters = defaultdict(set)
    for row in read(index_path):
        key = chain_id(row)
        require(key not in index, "Duplicate historical chain key")
        require(
            row["source_split"] in ("train", "val", "test"), "Unassigned historical source split"
        )
        original_clusters[row["cluster"]].add(row["source_split"])
        index[key] = (core(row), row["status"])
        index_status[row["status"]] += 1
        if row["status"] == "indexed":
            require(row["chain_id"] == key, "Chain identity/case changed")
            require(
                hashlib.sha256(row["sequence"].encode()).hexdigest() == row["sequence_id"],
                "Frozen chain sequence hash changed",
            )
            require(len(row["sequence"]) == row["length"], "Frozen chain sequence length changed")
    require(len(index) == 373556, "Historical full membership count")
    require(
        all(len(value) == 1 for value in original_clusters.values()),
        "Historical cluster split overlap",
    )

    eligible = {}
    eligible_sequences = {name: set() for name in SPLITS}
    eligible_clusters = {name: set() for name in SPLITS}
    for row in read(path("pdb_redo/splits/eligible-chains.jsonl")):
        key = chain_id(row)
        require(key not in eligible and key in index, "Invalid eligible chain membership")
        require(index[key] == (core(row), "indexed"), "Changed eligibility source identity")
        require(
            row["split"] == split(row["source_split"]), "Eligibility split normalization changed"
        )
        require(row["length"] >= 25, "Short chain eligible")
        eligible[key] = (core(row), row["split"])
        eligible_sequences[row["split"]].add(row["sequence_id"])
        eligible_clusters[row["split"]].add(row["cluster"])
    eligibility_excluded = set()
    blocked_clusters = set()
    eligibility_reason_counts = Counter()
    for row in read(path("pdb_redo/splits/excluded-chains.jsonl")):
        key = chain_id(row)
        require(
            key not in eligibility_excluded and key not in eligible,
            "Eligibility partition duplicates",
        )
        require(
            key in index and index[key][0] == core(row), "Excluded source chain identity changed"
        )
        require(row["split"] == split(row["source_split"]), "Excluded source split changed")
        eligibility_excluded.add(key)
        eligibility_reason_counts[row["exclusion_reason"]] += 1
        if row["exclusion_reason"] in (
            "heldout_pdb_or_homologous_cluster",
            "additional_gpu_supervised_homologous_cluster",
        ):
            blocked_clusters.add(row["cluster"])
    require(set(eligible) | eligibility_excluded == set(index), "Eligibility partition incomplete")
    require(len(eligible) == 315336, "Frozen eligible membership changed")
    no_overlaps(eligible_sequences, "Eligible pretraining sequence")
    no_overlaps(eligible_clusters, "Eligible pretraining cluster")
    del index
    decontamination = json.loads(path("pdb_redo/splits/decontamination.json").read_text())
    screening_audit = json.loads(path("reports/pdbredo-decontamination-audit.json").read_text())
    require(screening_audit["status"] == "pass", "Independent decontamination gate not passed")
    for name, expected in screening_audit["input_sha256"].items():
        require(sha(path(name)) == expected, "Frozen homology-screen input changed: " + name)
    for name, expected in screening_audit["gpu_alignment_sha256"].items():
        require(sha(path(name)) == expected, "Frozen GPU homology-screen output changed: " + name)
    for name, expected in decontamination["input_sha256"].items():
        require(sha(path(name)) == expected, "Frozen screening original input changed: " + name)
    target_fasta = "".join(f">{key}\n{catalog[key]}\n" for key in sorted(heldout_sequences))
    require(
        hashlib.sha256(target_fasta.encode()).hexdigest()
        == decontamination["heldout_fasta_sha256"],
        "Heldout sequence screen coverage changed",
    )

    run_path = path("provenance/pdbredo-graph-run.json")
    run = json.loads(run_path.read_text())
    require(
        run["eligible_sha256"] == sha(release / "pdb_redo/splits/eligible-chains.jsonl"),
        "Graph producer eligibility pin changed",
    )
    require(run["graph_policy_version"] == 2, "Unexpected PDB graph policy")
    acquisition_path = (
        root / "raw/pdb_redo" / ("snapshot-" + run["coordinate_snapshot"]) / "acquisition.json"
    )
    acquisition = json.loads(acquisition_path.read_text())
    require(acquisition["status"] == "complete", "Source coordinate acquisition incomplete")
    require(
        sha(acquisition_path) == run["coordinate_acquisition_sha256"], "Acquisition proof changed"
    )
    require(
        acquisition["eligible_manifest_sha256"] == run["eligible_sha256"],
        "Wrong coordinate selection",
    )

    repository = Path(__file__).resolve().parents[4]
    producer_code = [
        repository / "src/data/preprocessing/pdb_redo/graphs.py",
        repository / "src/data/preprocessing/structures/parse.py",
        repository / "src/data/preprocessing/structures/chemistry.py",
        repository / "src/graphs/construction.py",
    ]
    for code_path in producer_code:
        require(
            sha(code_path) == run["code_sha256"][code_path.name],
            "Frozen PDB producer dependency changed",
        )
    producer_fingerprint = hashlib.sha256()
    for source_path in (
        release / "pdb_redo/splits/eligible-chains.jsonl",
        acquisition_path,
        *producer_code,
    ):
        with source_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                producer_fingerprint.update(chunk)
    require(
        producer_fingerprint.hexdigest() == run["fingerprint"],
        "PDB producer fingerprint reconstruction differs",
    )

    pdb_manifest = path("manifests/pdb_redo.jsonl")
    attempted = set()
    graph_counts = Counter()
    graph_splits = defaultdict(Counter)
    graph_exclusion_reasons = Counter()
    source_guard = Counter()
    graph_sequences = {name: set() for name in SPLITS}
    graph_clusters = {name: set() for name in SPLITS}
    graph_pdbs = {name: set() for name in SPLITS}
    source_hashes = {}
    for row in read(pdb_manifest):
        key = chain_id(row)
        require(key == row["chain_id"] and key not in attempted, "Final PDB chain ID/uniqueness")
        require(
            key in eligible and eligible[key] == (core(row), row["split"]),
            "Graph not from identical frozen eligible chain",
        )
        require(row["parent_id"] == key and row["source_kind"] == "observed", "PDB source ancestry")
        require(row["status"] in ("complete", "excluded"), "Unfinished PDB graph row")
        attempted.add(key)
        graph_counts[row["status"]] += 1
        graph_splits[row["split"]][row["status"]] += 1
        actual = row.get("actual_source_sequence_ids")
        source_hash = row.get("source_coordinate_sha256")
        if source_hash is not None:
            require(
                len(source_hash) == 64 and set(source_hash) <= set("0123456789abcdef"),
                "Invalid source coordinate hash",
            )
            require(
                row["coordinate_snapshot"] == "snapshot-" + run["coordinate_snapshot"],
                "Mixed coordinate acquisition snapshot",
            )
            require(
                source_hashes.get(row["pdb_id"], source_hash) == source_hash,
                "Mixed source bytes for one PDB",
            )
            source_hashes[row["pdb_id"]] = source_hash
        if row["status"] == "complete":
            require(
                actual == [row["sequence_id"]], "Published source sequence identity not verified"
            )
            require(source_hash is not None, "Published graph has no source byte provenance")
            require(row["graph_policy_version"] == 2, "Published graph policy differs")
            require(row["artifacts"].keys() == {"graph", "metadata"}, "PDB artifact contract")
            require(row["cluster"] not in blocked_clusters, "Blocked historical cluster published")
            require(
                row["pdb_id"] not in heldout_pdbs, "Heldout supervised PDB published in pretraining"
            )
            require(
                row["sequence_id"] not in heldout_sequences, "Heldout supervised sequence published"
            )
            graph_sequences[row["split"]].add(row["sequence_id"])
            graph_clusters[row["split"]].add(row["cluster"])
            graph_pdbs[row["split"]].add(row["pdb_id"])
            source_guard["accepted_identity_verified"] += 1
        else:
            require(
                bool(row.get("reason")) and not row.get("artifacts"), "Bad PDB exclusion record"
            )
            graph_exclusion_reasons[row["reason"].split(":", 1)[0]] += 1
            if actual is None:
                source_guard["excluded_before_identity_check"] += 1
            elif actual == [row["sequence_id"]]:
                source_guard["excluded_after_identity_verified"] += 1
            else:
                require(
                    "Source full-chain sequence changed" in row["reason"],
                    "Sequence mismatch exclusion lacks source guard reason",
                )
                source_guard["excluded_source_identity_mismatch"] += 1
    require(attempted == set(eligible), "Final PDB attempted membership incomplete or extra")
    processing_path = path("reports/pdbredo-processing.json")
    processing = json.loads(processing_path.read_text())
    require(processing["status"] == "complete", "PDB processing not finalized")
    require(processing["eligible_chains"] == len(eligible), "Processing eligible count differs")
    require(
        processing["processed_chains"] == graph_counts["complete"],
        "Processing complete count differs",
    )
    require(
        processing["excluded_chains"] == graph_counts["excluded"],
        "Processing excluded count differs",
    )
    sequence_overlap = no_overlaps(graph_sequences, "Published PDB sequence")
    cluster_overlap = no_overlaps(graph_clusters, "Published PDB cluster")
    train_overlap = {name: len(sequence_sets["train"] & graph_sequences[name]) for name in SPLITS}
    for name in (
        "manifests/pdbredo-shards.json",
        "manifests/augmentation-shards.json",
        "reports/augmentation-generation.json",
        "provenance/augmentation-run.json",
    ):
        path(name)
    report = {
        "status": "pass",
        "generated_at": datetime.now(UTC).isoformat(),
        "scope": "Final metadata-only membership, splits, ancestry and frozen sequence protection",
        "canonical": {
            "source_examples": len(source),
            "complete": len(canonical),
            "quarantined": len(quarantined),
            "official_test_membership_exact": True,
            "frozen_split_counts": {key: len(value) for key, value in ids.items()},
            "published_by_split": dict(Counter(row["split"] for row in canonical_rows)),
            "deposition_overlaps": pdb_overlaps,
            "shared_train_validation_depositions": shared_depositions,
            "validation_deposition_sensitivity": {
                "recommendation": (
                    "Optionally report a secondary deposition-disjoint validation result on the "
                    "same subset for every model; preserve the published frozen split."
                ),
                "exclude_validation_example_ids": sensitivity_exclusions,
                "remaining_validation_examples": len(ids["validation"])
                - len(sensitivity_exclusions),
            },
            "protocol_interpretation": (
                "The declared supervised protocol preserves official train/test membership and "
                "whole release sequence groups, with zero exact full-chain sequence sharing. "
                "It does not require whole-deposition validation separation. The two shared "
                "assemblies contain distinct nanobody/SecA and nanobody/SecE chain pairs."
            ),
            "group_overlaps": group_overlaps,
            "full_sequence_overlaps": canonical_sequence_overlaps,
        },
        "shared_embeddings": {
            "catalog_sequences": len(catalog),
            "embedding_sequences": len(embeddings),
            "graph_sequence_links": len(links),
            "full_supervised_coverage": True,
            "scope": "Supervised full chains; augmented views inherit canonical identities",
        },
        "augmentations": {
            "accepted": augmentation_counts["complete"],
            "excluded": augmentation_counts["excluded"],
            "targeted_training_parents": len(training_parents),
            "covered_training_parents": len(augmentation_parent_ids),
            "all_descendants_training_only": True,
            "all_label_and_sequence_ancestry_preserved": True,
        },
        "pdb_redo": {
            "historical_chains": old_audit["logical_chains"],
            "historical_index_status": dict(index_status),
            "eligible_chains": len(eligible),
            "eligibility_excluded_chains": len(eligibility_excluded),
            "eligibility_exclusion_reasons": dict(eligibility_reason_counts),
            "all_frozen_eligible_chains_accounted_for_once": True,
            "graph_status": dict(graph_counts),
            "graph_status_by_split": {key: dict(value) for key, value in graph_splits.items()},
            "graph_exclusion_exception_classes": dict(graph_exclusion_reasons),
            "source_sequence_guard": dict(source_guard),
            "source_coordinate_snapshot": run["coordinate_snapshot"],
            "coordinate_source": run["coordinate_source"],
            "recorded_source_pdb_hashes": len(source_hashes),
            "published_full_sequence_overlaps": sequence_overlap,
            "published_cluster_overlaps": cluster_overlap,
        },
        "cross_component": {
            "heldout_supervised_pdb_ids_screened": len(heldout_pdbs),
            "accepted_heldout_supervised_full_sequences_screened": len(heldout_sequences),
            "published_pretraining_heldout_supervised_pdb_overlaps": 0,
            "published_pretraining_heldout_supervised_sequence_overlaps": 0,
            "published_pretraining_blocked_cluster_overlaps": 0,
            "allowed_supervised_training_sequence_overlap_with_pretraining": train_overlap,
            "homology_protection": (
                "Final PDB graphs are a subset of the exact independently screened eligible set. "
                "Every accepted live-source full-chain hash equals its frozen screened identity."
            ),
        },
        "source_anchors": {
            "original_supervised_csv_sha256": sha(source_csv),
            "pdb_acquisition_sha256": sha(acquisition_path),
            "pdb_graph_run_fingerprint": run["fingerprint"],
            "augmentation_generation_fingerprint": augmentation_audit["generation_fingerprint"],
        },
        "artifact_sha256": {name: sha(release / name) for name in sorted(pins)},
        "auditor_implementation_sha256": sha(Path(__file__)),
        "limitations": [
            "Two validation examples share experimental PDB assemblies with training examples "
            "(6itc and 8ya0) despite distinct partner chains, release groups and sequences. "
            "They are not deposition-independent; report the optional 516-example sensitivity "
            "subset when this stricter evaluation is desired.",
            "Augmentation clash checks use the full native source assembly as physical context; "
            "that context can include other chains from these shared depositions. Neither their "
            "validation labels nor interpartner contacts are model input features.",
            "This metadata proof complements separate physical and packaging audits; it does not "
            "scan graph tensors or whole shards.",
            "Historical RDE cluster assignment is preserved. Sequence screening is not proof of "
            "absence of remote structural homology.",
            "Supervised training overlap with structural pretraining is permitted; supervised "
            "validation/test PDBs and linked full-chain sequences are excluded.",
            "The structural-pretraining exclusion protocol does not establish that external "
            "pretrained ESM weights never encountered evaluation sequences.",
        ],
    }
    destination = release / "reports/final-split-lineage-audit.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--release-id", default="v0.1.0-draft")
    args = parser.parse_args()
    report = audit(data_root(args.data_root), args.release_id)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
