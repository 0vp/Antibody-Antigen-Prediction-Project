"""Process the supervised release into independent, portable model inputs."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from data.paths import data_root
from data.preprocessing.annotations.accessibility import accessibility
from data.preprocessing.annotations.contacts import contact_labels
from data.preprocessing.sabdab2.sources import source_collisions, source_file
from data.preprocessing.sabdab2.splits import make_splits
from data.preprocessing.structures.chemistry import load_templates, prepare_templates
from data.preprocessing.structures.parse import parse_partner, read_block
from data.preprocessing.structures.roles import resolve_roles
from data.preprocessing.structures.sequences import normalize_metadata
from graphs.construction import construct_graph


def write_npz(path, arrays):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def example_directory(release: Path, instance: str) -> Path:
    """Use an ID digest so case-insensitive filesystems cannot merge examples."""
    key = hashlib.sha256(instance.encode()).hexdigest()
    return release / "sabdab2/canonical/examples" / key


def migrate_cached_directories(rows, release):
    """Move only identity-verified legacy caches, preserving valid graph work."""
    for row in rows:
        instance = row["INSTANCE"]
        destination = example_directory(release, instance)
        legacy = release / "sabdab2/canonical/examples" / instance
        if destination.exists() or not (legacy / "complete.json").is_file():
            continue
        record = json.loads((legacy / "complete.json").read_text())
        if record.get("example_id") != instance:
            continue
        legacy.rename(destination)
        record["artifact_dir"] = destination.relative_to(release).as_posix()
        (destination / "complete.json").write_text(json.dumps(record) + "\n")


def adopt_graph_policy(release, audit_path):
    """Upgrade only graphs proven unchanged by the complete old-policy SG sweep."""
    audit = json.loads(audit_path.read_text())
    manifest = release / "manifests/examples.jsonl"
    if audit.get("manifest_sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Disulfide audit does not bind the current packaged manifest")
    records = [json.loads(line) for line in manifest.open()]
    if audit.get("examples_scanned") != len(records):
        raise ValueError("Disulfide audit is not exhaustive")
    affected = {item["example_id"] for item in audit["findings"]}
    explicit_path = release / "reports/explicit-sg-candidate-audit.json"
    explicit = json.loads(explicit_path.read_text())
    if explicit.get("manifest_sha256") != audit["manifest_sha256"] or explicit.get(
        "graphs_scanned"
    ) != 2 * len(records):
        raise ValueError("Explicit SG audit is not exhaustive or targets another manifest")
    affected.update(item["example_id"] for item in explicit["findings"])
    upgraded = []
    for record in records:
        identifier = record["example_id"]
        if identifier in affected:
            continue
        directory = example_directory(release, identifier)
        path = directory / "complete.json"
        cached = json.loads(path.read_text())
        if cached.get("example_id") != identifier or cached.get("pipeline_version") != 5:
            raise ValueError("Cannot adopt stale or mismatched graph cache")
        for role in ["antibody", "antigen"]:
            if cached["files"][role + ".npz"] != record["artifacts"][role]["sha256"]:
                raise ValueError("Cached graph differs from the exhaustive disulfide audit")
        cached["graph_policy_version"] = 2
        cached["disulfide_candidates"] = {
            role: {"ambiguous": 0, "suppressed": 0} for role in ["antibody", "antigen"]
        }
        path.write_text(json.dumps(cached) + "\n")
        upgraded.append(identifier)
    (release / "reports/graph-policy-adoption.json").write_text(
        json.dumps(
            {
                "graph_policy_version": 2,
                "audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                "explicit_sg_audit_sha256": hashlib.sha256(explicit_path.read_bytes()).hexdigest(),
                "source_manifest_sha256": audit["manifest_sha256"],
                "unchanged_examples_adopted": len(upgraded),
                "affected_examples_requiring_rebuild": sorted(affected),
                "rationale": "Rebuild every SG multi-partner case; other graphs are identical.",
            },
            indent=2,
        )
        + "\n"
    )
    return affected


def process_one(task):
    row, raw, release, chemistry = task
    release = Path(release)
    out = example_directory(release, row["INSTANCE"])
    try:
        source = source_file(Path(raw), row["INSTANCE"])
        if (out / "complete.json").exists():
            cached = json.loads((out / "complete.json").read_text())
            if cached.get("example_id") != row["INSTANCE"]:
                raise ValueError("Cached artifact identity differs from requested example")
            collision_verified = not row.get("_source_collision", False) or cached.get(
                "case_collision_source_verified", False
            )
            if (
                cached.get("pipeline_version") == 5
                and cached.get("graph_policy_version") == 2
                and not row.get("_force_reprocess", False)
                and collision_verified
                and cached.get("source_sha256") == hashlib.sha256(source.read_bytes()).hexdigest()
            ):
                return cached
        templates = load_templates(Path(chemistry))
        block = read_block(source)
        roles, role_resolution = resolve_roles(block, row)
        antibody_chains = roles["antibody"]
        antigen_chains = roles["antigen"]
        ab = parse_partner(block, antibody_chains, templates)
        ag = parse_partner(block, antigen_chains, templates)
        labels = contact_labels(ab, ag)
        quality_flags = []
        if not labels["epitope_labels"].any():
            quality_flags.append("no_observed_contacts_at_4A_not_proof_of_nonbinding")
        out.mkdir(parents=True, exist_ok=True)
        disulfide_candidates = {}
        for name, partner in [("antibody", ab), ("antigen", ag)]:
            graph = construct_graph(partner, templates)
            ambiguous = graph.get("ambiguous_disulfide_candidate_pairs", np.empty((2, 0)))
            suppressed = graph.get("suppressed_disulfide_candidate_pairs", np.empty((2, 0)))
            disulfide_candidates[name] = {
                "ambiguous": int(ambiguous.shape[1]),
                "suppressed": int(suppressed.shape[1]),
            }
            if ambiguous.shape[1]:
                if "ambiguous_disulfide_candidates_not_assigned" not in quality_flags:
                    quality_flags.append("ambiguous_disulfide_candidates_not_assigned")
            if suppressed.shape[1]:
                flag = "disulfide_candidates_suppressed_by_explicit_connectivity"
                if flag not in quality_flags:
                    quality_flags.append(flag)
            graph.update(accessibility(partner))
            rotation_seed = int(
                hashlib.sha256((row["INSTANCE"] + name).encode()).hexdigest()[:8], 16
            )
            rotation = Rotation.random(random_state=rotation_seed).as_matrix()
            graph["positions"] = (graph["positions"] @ rotation.T).astype(np.float32)
            write_npz(out / f"{name}.npz", graph)
            metadata = {
                "residues": partner["residues"],
                "chains": partner["chains"],
                "input_coordinate_policy": "independently centered and independently rotated",
                "source_kind": "observed",
                "input_rotation": rotation.tolist(),
                "ignored_structure_links": partner.get("ignored_links", []),
                "sequence_hashes": {
                    k: hashlib.sha256(v["sequence"].encode()).hexdigest()
                    for k, v in partner["chains"].items()
                },
            }
            normalize_metadata(metadata)
            (out / f"{name}.json").write_text(json.dumps(metadata) + "\n")
        write_npz(out / "labels.npz", labels)
        record = {
            "pipeline_version": 5,
            "graph_policy_version": 2,
            "example_id": row["INSTANCE"],
            "parent_id": row["INSTANCE"],
            "source_kind": "observed",
            "split": row["split"],
            "source_split": row["ab_ag_split"],
            "group_id": row["ab_ag_cluster"],
            "pdb_id": row["PDB_ID"],
            "method": row["method"],
            "resolution": row["resolution"],
            "status": "complete",
            "artifact_dir": out.relative_to(release).as_posix(),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "case_collision_source_verified": row.get("_source_collision", False),
            "antibody_atoms": len(ab["positions"]),
            "antigen_atoms": len(ag["positions"]),
            "antibody_residues": len(ab["residues"]),
            "antigen_residues": len(ag["residues"]),
            "epitope_residues": int(labels["epitope_labels"].sum()),
            "strict_valid_residues": int(labels["strict_label_mask"].sum()),
            "contact_pairs": int(labels["contact_pairs"].shape[1]),
            "quality_flags": quality_flags,
            "disulfide_candidates": disulfide_candidates,
            "role_resolution": role_resolution,
            "antibody_chains": antibody_chains,
            "antigen_chains": antigen_chains,
            "all_antigen_types": row["agtypes"],
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(out.iterdir())
                if p.is_file() and not p.name.startswith("._") and p.name != "complete.json"
            },
        }
        (out / "complete.json").write_text(json.dumps(record) + "\n")
        return record
    except Exception as error:
        return {
            "pipeline_version": 5,
            "example_id": row["INSTANCE"],
            "parent_id": row["INSTANCE"],
            "split": row["split"],
            "source_split": row["ab_ag_split"],
            "group_id": row["ab_ag_cluster"],
            "status": "excluded",
            "reason": f"{type(error).__name__}: {error}",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force-example", action="append", default=[], metavar="EXAMPLE_ID")
    parser.add_argument("--adopt-graph-policy-from", type=Path, metavar="AUDIT_JSON")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    if not (release / "release.json").is_file():
        raise ValueError("Initialize the release first")
    raw = root / "raw/sabdab2/0.2.0/extracted/splits_final"
    chemistry = prepare_templates(root)
    rows = make_splits(raw / "abag_split.csv", release / "sabdab2/splits")
    forced = set(args.force_example)
    if args.adopt_graph_policy_from:
        forced.update(adopt_graph_policy(release, args.adopt_graph_policy_from))
    if forced - {row["INSTANCE"] for row in rows}:
        raise ValueError("Unknown force-reprocess example ID")
    collisions = source_collisions(raw)
    for row in rows:
        row["_source_collision"] = row["INSTANCE"] in collisions
        row["_force_reprocess"] = row["INSTANCE"] in forced
    if args.limit:
        rows = rows[: args.limit]
    migrate_cached_directories(rows, release)
    manifests = release / "manifests"
    manifests.mkdir(exist_ok=True)
    output = manifests / ("sabdab2-smoke.jsonl" if args.limit else "sabdab2.jsonl")
    tasks = [(r, str(raw), str(release), str(chemistry)) for r in rows]
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        output.open("w", buffering=1) as stream,
    ):
        for index, result in enumerate(pool.map(process_one, tasks, chunksize=1), 1):
            stream.write(json.dumps(result) + "\n")
            if index % 25 == 0 or args.limit:
                print(
                    index,
                    result["example_id"],
                    result["status"],
                    result.get("reason", ""),
                    flush=True,
                )
    print(output, flush=True)


if __name__ == "__main__":
    main()
