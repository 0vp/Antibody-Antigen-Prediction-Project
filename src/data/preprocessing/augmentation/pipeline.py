"""Generate bounded native-centered sidechain robustness views on a compute worker.

Only canonical training parents are used. The full observed residue-contact matrix
must remain unchanged. Coordinate-dependent features are recomputed; unchanged
partner inputs, labels, CDRs and sequence representations retain canonical ancestry.
"""

import argparse
import copy
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.packaging.reader import ReleaseReader
from data.packaging.shards import Shards
from data.paths import data_root
from data.preprocessing.annotations.accessibility import accessibility
from data.preprocessing.annotations.contacts import contact_labels
from data.preprocessing.augmentation import geometry
from data.preprocessing.sabdab2.sources import source_file
from data.preprocessing.structures.chemistry import load_templates
from data.preprocessing.structures.parse import parse_partner, read_block
from data.preprocessing.structures.roles import resolve_roles
from graphs.construction import construct_graph

METHOD = "sidechain-chi1-v1"
CONFIG = {
    "method": METHOD,
    "seed": 230224,
    "sigma_degrees": 7.5,
    "minimum_absolute_angle_degrees": 2.0,
    "maximum_absolute_angle_degrees": 15.0,
    "maximum_residues": 8,
    "eligible_residue_fraction": 0.02,
    "maximum_attempts_per_view": 24,
    "minimum_changed_atom_rmsd_angstrom": 0.05,
    "maximum_atom_displacement_angstrom": 1.5,
    "severe_heavyatom_overlap_angstrom": 0.4,
    "existing_overlap_worsening_tolerance_angstrom": 0.02,
    "views": ["antigen", "antibody"],
    "contact_cutoff_angstrom": 4.0,
    "covalent_contact_guard_angstrom": 1.9,
    "metal_coordination_guard_angstrom": 3.0,
    "canonical_coordinate_tolerance_angstrom": 2e-4,
    "maximum_covalent_length_error_angstrom": 1e-8,
    "backoff_half_after_attempt": 12,
    "backoff_single_after_attempt": 18,
    "site_selection": "antibody CDR / antigen surface preferred; then all safe sites",
    "label_policy": "exact full observed 4A residue-contact matrix invariant",
    "clash_policy": (
        "resolved coherent first-model source heavy atoms; no new/worsened severe pairs"
    ),
    "interpretation": (
        "bounded torsion robustness views; not an equilibrium or predicted-fold ensemble"
    ),
}
READERS = {}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def npz_bytes(arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def json_bytes(value):
    return gzip.compress((json.dumps(value) + "\n").encode(), compresslevel=1, mtime=0)


def canonical_check(partner, graph, metadata):
    for key in (
        "atomic_numbers",
        "atom_names",
        "atom_to_residue",
        "occupancy",
        "experimental_b_factor",
    ):
        if not np.array_equal(partner[key], graph[key]):
            raise RuntimeError(f"Canonical source/graph atom correspondence changed: {key}")
    if partner["residues"] != metadata["residues"]:
        raise RuntimeError("Canonical source/residue correspondence changed")
    rotation = np.asarray(metadata["input_rotation"])
    centered = partner["positions"] - partner["positions"].mean(axis=0)
    error = float(np.max(np.abs(centered @ rotation.T - graph["positions"])))
    if error > CONFIG["canonical_coordinate_tolerance_angstrom"]:
        raise RuntimeError(f"Canonical coordinate/source mismatch: {error}")
    return error


def make_view(
    role,
    parent,
    partners,
    graphs,
    metadata,
    environment,
    environment_elements,
    protected,
    baseline_labels,
    source_sha,
    templates,
    cdr_mask,
):
    partner = partners[role]
    other = partners["antibody" if role == "antigen" else "antigen"]
    protection_context = np.concatenate((environment, other["positions"]))
    protection_elements = np.concatenate((environment_elements, other["atomic_numbers"]))
    candidates, adjacency = geometry.eligible_chi1(
        partner,
        graphs[role],
        protection_context,
        protection_elements,
        protected,
        covalent_contact_guard=CONFIG["covalent_contact_guard_angstrom"],
        metal_coordination_guard=CONFIG["metal_coordination_guard_angstrom"],
    )
    preferred = [
        site
        for site in candidates
        if (
            bool(graphs[role]["surface_mask"][site["residue_index"]])
            if role == "antigen"
            else bool(cdr_mask[site["residue_index"]])
        )
    ]
    identifier = parent["example_id"] + "::" + METHOD + "::" + role
    seed_hex = hashlib.sha256((identifier + ":" + str(CONFIG["seed"])).encode()).hexdigest()[:16]
    record = {
        **{key: value for key, value in parent.items() if key != "artifacts"},
        "example_id": identifier,
        "parent_id": parent["example_id"],
        "embedding_parent_id": parent["example_id"],
        "source_kind": "augmented",
        "split": "train",
        "augmentation_method": METHOD,
        "variant_role": role,
        "seed_hex": seed_hex,
        "eligible_residues": len(candidates),
        "preferred_eligible_residues": len(preferred),
    }
    if not candidates:
        return record | {
            "status": "excluded",
            "reason": "no safe complete chi1 sites",
            "attempts": 0,
        }, None
    rng = np.random.default_rng(int(seed_hex, 16))
    ab = partners["antibody"]
    ag = partners["antigen"]
    n_ab = len(ab["positions"])
    native = np.concatenate((ab["positions"], ag["positions"], environment))
    elements = np.concatenate((ab["atomic_numbers"], ag["atomic_numbers"], environment_elements))
    radii = geometry.atomic_radii(elements)
    topology = geometry.local_topology_exclusions(geometry.covalent_adjacency(graphs["antibody"]))
    topology.update(
        geometry.local_topology_exclusions(geometry.covalent_adjacency(graphs["antigen"]), n_ab)
    )
    offset = 0 if role == "antibody" else n_ab
    rejected = Counter(
        {
            "perturbation_magnitude": 0,
            "introduced_or_worsened_heavyatom_overlap": 0,
            "changed_full_residue_contact_matrix": 0,
        }
    )
    accepted = None
    for attempt in range(1, CONFIG["maximum_attempts_per_view"] + 1):
        pool = (
            preferred
            if preferred and attempt <= CONFIG["backoff_half_after_attempt"]
            else candidates
        )
        selected_pool = (
            ("CDR" if role == "antibody" else "surface") if pool is preferred else "all_safe_sites"
        )
        count = min(
            CONFIG["maximum_residues"],
            max(1, int(np.ceil(len(pool) * CONFIG["eligible_residue_fraction"]))),
        )
        if attempt > CONFIG["backoff_half_after_attempt"]:
            count = max(1, count // 2)
        if attempt > CONFIG["backoff_single_after_attempt"]:
            count = 1
        choices = rng.choice(len(pool), size=count, replace=False)
        xyz = partner["positions"].copy()
        changes = []
        moved = set()
        for choice in choices:
            site = pool[int(choice)]
            angle = float(rng.normal(0, CONFIG["sigma_degrees"]))
            while (
                not CONFIG["minimum_absolute_angle_degrees"]
                <= abs(angle)
                <= CONFIG["maximum_absolute_angle_degrees"]
            ):
                angle = float(rng.normal(0, CONFIG["sigma_degrees"]))
            ca, cb = site["axis"]
            indices = site["moved_atoms"]
            xyz[indices] = geometry.rotation_about_axis(
                xyz[indices], xyz[cb], xyz[cb] - xyz[ca], angle
            )
            moved.update(indices)
            residue = partner["residues"][site["residue_index"]]
            changes.append({**site, "residue": residue, "angle_degrees": angle})
        moved = np.asarray(sorted(moved), dtype=np.int32)
        displacement = np.linalg.norm(xyz[moved] - partner["positions"][moved], axis=1)
        rmsd = float(np.sqrt(np.mean(displacement**2)))
        maximum = float(displacement.max())
        if (
            not np.isfinite(xyz).all()
            or rmsd < CONFIG["minimum_changed_atom_rmsd_angstrom"]
            or maximum > CONFIG["maximum_atom_displacement_angstrom"]
        ):
            rejected["perturbation_magnitude"] += 1
            continue
        proposed = native.copy()
        proposed[offset : offset + len(xyz)] = xyz
        okay, clash_stats = geometry.clash_delta(
            native,
            proposed,
            moved + offset,
            radii,
            topology,
            overlap_limit=CONFIG["severe_heavyatom_overlap_angstrom"],
            worsening_tolerance=CONFIG["existing_overlap_worsening_tolerance_angstrom"],
        )
        if not okay:
            rejected["introduced_or_worsened_heavyatom_overlap"] += 1
            continue
        alternate = dict(partner, positions=xyz)
        labels = contact_labels(
            alternate if role == "antibody" else ab,
            alternate if role == "antigen" else ag,
            cutoff=CONFIG["contact_cutoff_angstrom"],
        )
        if not np.array_equal(labels["contact_pairs"], baseline_labels["contact_pairs"]):
            rejected["changed_full_residue_contact_matrix"] += 1
            continue
        covalent = graphs[role]["edge_index"][:, graphs[role]["edge_type"] == 0]
        old_lengths = np.linalg.norm(
            partner["positions"][covalent[0]] - partner["positions"][covalent[1]], axis=1
        )
        new_lengths = np.linalg.norm(xyz[covalent[0]] - xyz[covalent[1]], axis=1)
        bond_error = float(np.max(np.abs(old_lengths - new_lengths), initial=0))
        if bond_error > CONFIG["maximum_covalent_length_error_angstrom"]:
            raise RuntimeError("Bridge rotation changed a covalent bond length")
        accepted = (
            alternate,
            changes,
            attempt,
            rmsd,
            maximum,
            bond_error,
            clash_stats,
            selected_pool,
        )
        break
    if accepted is None:
        return record | {
            "status": "excluded",
            "reason": "bounded attempts exhausted",
            "attempts": CONFIG["maximum_attempts_per_view"],
            "rejected_attempts": dict(rejected),
        }, None
    alternate, changes, attempt, rmsd, maximum, bond_error, clash_stats, selected_pool = accepted
    # Construct with the same chemistry/neighbor policy, and refresh isolated-partner SASA.
    graph = construct_graph(alternate, templates)
    graph.update(accessibility(alternate))
    rotation = np.asarray(metadata[role]["input_rotation"])
    graph["positions"] = (graph["positions"] @ rotation.T).astype(np.float32)
    mapping = copy.deepcopy(metadata[role])
    mapping.update(
        source_kind="augmented",
        parent_id=parent["example_id"],
        augmentation_method=METHOD,
        experimental_annotations_source=(
            "canonical parent observations; not synthetic-coordinate confidence"
        ),
        input_coordinate_policy="independently centered; canonical parent's independent rotation",
    )
    provenance = {
        "method": METHOD,
        "config": CONFIG,
        "parent_id": parent["example_id"],
        "variant_role": role,
        "source_sha256": source_sha,
        "seed_hex": seed_hex,
        "changes": changes,
        "attempts": attempt,
        "rejected_attempts": dict(rejected),
        "selected_site_pool": selected_pool,
        "environment_heavy_atoms": len(environment),
        "minimum_environment_scope": "all resolved coherent first-model source heavy atoms",
        "changed_atom_rmsd_angstrom": rmsd,
        "maximum_atom_displacement_angstrom": maximum,
        "maximum_covalent_length_error_angstrom": bond_error,
        "heavyatom_clash_proxy": clash_stats,
        "full_observed_residue_contact_matrix_identical": True,
        "geometry_fields_recomputed": [
            "positions",
            "edge_index",
            "edge_distance",
            "atom_sasa",
            "residue_sasa",
            "surface_mask",
        ],
        "inherited_annotations": [
            "observed labels and uncertainty masks",
            "CDR masks",
            "full sequences/ESM IDs",
            "occupancy",
            "B factors",
        ],
    }
    record.update(
        status="complete",
        attempts=attempt,
        rejected_attempts=dict(rejected),
        changed_residues=len(changes),
        changed_atoms=sum(len(x["moved_atoms"]) for x in changes),
        changed_atom_rmsd_angstrom=rmsd,
        maximum_atom_displacement_angstrom=maximum,
        selected_site_pool=selected_pool,
        environment_heavy_atoms=len(environment),
        artifacts=dict(parent["artifacts"]),
    )
    return record, {
        role: npz_bytes(graph),
        role + "_metadata": json_bytes(mapping),
        "augmentation_provenance": json_bytes(provenance),
    }


def process_parent(task):
    parent, row, raw, release, chemistry = task
    release = Path(release)
    reader = READERS.setdefault(str(release), ReleaseReader(release))
    try:
        source = source_file(Path(raw), parent["example_id"])
        source_sha = sha(source)
        if source_sha != parent["source_sha256"]:
            raise RuntimeError("Pinned native source differs from canonical parent")
        block = read_block(source)
        templates = load_templates(Path(chemistry))
        roles, _ = resolve_roles(block, row)
        partners = {role: parse_partner(block, chains, templates) for role, chains in roles.items()}
        graphs = {role: reader.read_artifact(parent["artifacts"][role]) for role in roles}
        metadata = {
            role: reader.read_artifact(parent["artifacts"][role + "_metadata"]) for role in roles
        }
        for role in roles:
            canonical_check(partners[role], graphs[role], metadata[role])
        canonical_labels = reader.read_artifact(parent["artifacts"]["labels"])
        baseline = contact_labels(
            partners["antibody"], partners["antigen"], cutoff=CONFIG["contact_cutoff_angstrom"]
        )
        for key in ("contact_pairs", "epitope_labels"):
            if not np.array_equal(baseline[key], canonical_labels[key]):
                raise RuntimeError("Native source contact labels differ from canonical parent")
        environment, environment_elements, protected = geometry.source_environment(
            block, list(partners.values())
        )
        cdr = reader.read_artifact(parent["artifacts"]["cdr"])["cdr_mask"]
        return [
            make_view(
                role,
                parent,
                partners,
                graphs,
                metadata,
                environment,
                environment_elements,
                protected,
                baseline,
                source_sha,
                templates,
                cdr,
            )
            for role in CONFIG["views"]
        ]
    except geometry.UnsafeAugmentationContext as error:
        return [
            (
                {
                    "example_id": parent["example_id"] + "::" + METHOD + "::" + role,
                    "parent_id": parent["example_id"],
                    "split": "train",
                    "source_kind": "augmented",
                    "variant_role": role,
                    "status": "excluded",
                    "attempts": 0,
                    "augmentation_method": METHOD,
                    "reason": f"{type(error).__name__}: {error}",
                },
                None,
            )
            for role in CONFIG["views"]
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    raw = root / "raw/sabdab2/0.2.0/extracted/splits_final"
    source_index = release / "manifests/examples.jsonl"
    parents = [
        record for line in source_index.open() if (record := json.loads(line))["split"] == "train"
    ]
    train_ids = set((release / "sabdab2/splits/train.txt").read_text().splitlines())
    if len(parents) != 4659 or not {p["example_id"] for p in parents} <= train_ids:
        raise ValueError("Frozen accepted supervised training membership mismatch")
    with (raw / "abag_split.csv").open() as stream:
        rows = {row["INSTANCE"]: row for row in csv.DictReader(stream)}
    suffix = "-smoke" if args.limit else ""
    if args.limit:
        parents = parents[: args.limit]
    dependency_paths = {
        Path(__file__).resolve(),
        Path(geometry.__file__).resolve(),
        Path(sys.modules["data.preprocessing.structures.sequences"].__file__).resolve(),
        *[
            Path(sys.modules[obj.__module__].__file__).resolve()
            for obj in (
                parse_partner,
                read_block,
                source_file,
                load_templates,
                construct_graph,
                accessibility,
                contact_labels,
                resolve_roles,
                Shards,
                ReleaseReader,
                data_root,
            )
        ],
    }
    repository = Path(__file__).resolve().parents[4]
    dependencies = {
        str(path.relative_to(repository)): sha(path) for path in sorted(dependency_paths)
    }
    chemistry_hashes = {
        path.name: sha(path)
        for path in sorted((root / "raw/chemistry/ccd").iterdir())
        if path.is_file() and not path.name.startswith(".")
    }
    if len(load_templates(root / "raw/chemistry/ccd")) != 23:
        raise ValueError("Expected the pinned 23-residue CCD template set")
    inputs = {
        "parent_manifest_sha256": sha(source_index),
        "source_csv_sha256": sha(raw / "abag_split.csv"),
        "source_archive_sha256": sha(root / "raw/sabdab2/0.2.0/splits.tar.gz"),
        "split_sha256": {
            name: sha(release / f"sabdab2/splits/{name}.txt")
            for name in ("train", "validation", "test")
        },
        "code_sha256": dependencies,
        "ccd_sha256": chemistry_hashes,
        "uv_lock_sha256": sha(repository / "uv.lock"),
    }
    fingerprint = hashlib.sha256(
        json.dumps(inputs, sort_keys=True).encode()
        + json.dumps(CONFIG, sort_keys=True).encode()
        + json.dumps([parent["example_id"] for parent in parents]).encode()
    ).hexdigest()
    run_path = release / f"provenance/augmentation-run{suffix}.json"
    if run_path.exists() and json.loads(run_path.read_text())["fingerprint"] != fingerprint:
        raise ValueError("Augmentation code/input/config changed; use a fresh augmentation version")
    run_path.write_text(
        json.dumps({"fingerprint": fingerprint, "config": CONFIG, "inputs": inputs}, indent=2)
        + "\n"
    )
    manifest = release / f"manifests/augmentations{suffix}.jsonl"
    retained = []
    if manifest.exists():
        lines = manifest.read_text().splitlines()
        for line_index, line in enumerate(lines):
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                if line_index != len(lines) - 1:
                    raise ValueError("Corrupt non-final augmentation manifest record") from None
                continue
            if item["status"] != "complete" or all(
                (release / ref["shard"]).is_file() for ref in item["artifacts"].values()
            ):
                retained.append(item)
    if len({record["example_id"] for record in retained}) != len(retained):
        raise ValueError("Duplicate augmentation view identities")
    parent_by_id = {parent["example_id"]: parent for parent in parents}
    with ReleaseReader(release) as verifier:
        for record in retained:
            parent = parent_by_id.get(record["parent_id"])
            if parent is None or record["split"] != "train":
                raise ValueError("Stale or nontraining augmentation ancestry")
            if record["status"] != "complete":
                continue
            if record["augmentation_method"] != METHOD:
                raise ValueError("Cached augmentation method differs")
            for key, reference in record["artifacts"].items():
                if reference["shard"].startswith(f"sabdab2/augmentations/{METHOD}{suffix}/"):
                    verifier.read_artifact(reference)
                elif reference != parent["artifacts"].get(key):
                    raise ValueError("Inherited cached artifact differs from canonical parent")
            provenance = verifier.read_artifact(record["artifacts"]["augmentation_provenance"])
            if provenance["method"] != METHOD or provenance["config"] != CONFIG:
                raise ValueError("Cached augmentation provenance changed")
    done_parents = {item["parent_id"] for item in retained}
    counts_per_parent = Counter(item["parent_id"] for item in retained)
    done_parents = {key for key in done_parents if counts_per_parent[key] == 2}
    retained = [item for item in retained if item["parent_id"] in done_parents]
    manifest.write_text("".join(json.dumps(item) + "\n" for item in retained))
    component = f"sabdab2/augmentations/{METHOD}{suffix}"
    writer = Shards(release, component, "train", resume=True)
    results = list(retained)
    tasks = [
        (p, rows[p["example_id"]], str(raw), str(release), str(root / "raw/chemistry/ccd"))
        for p in parents
        if p["example_id"] not in done_parents
    ]
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        manifest.open("a", buffering=1) as stream,
    ):
        for parent_results in pool.map(process_parent, tasks, chunksize=1):
            for record, payloads in parent_results:
                if payloads is not None:
                    key = hashlib.sha256(record["example_id"].encode()).hexdigest()
                    for name, payload in payloads.items():
                        extension = ".npz" if name in ("antibody", "antigen") else ".json.gz"
                        record["artifacts"][name] = writer.add(f"{key}/{name}{extension}", payload)
                record.pop("_chemistry", None)
                results.append(record)
                stream.write(json.dumps(record) + "\n")
            if len(results) % 50 == 0:
                print(
                    len(results),
                    "views",
                    sum(r["status"] == "complete" for r in results),
                    "accepted",
                    flush=True,
                )
    writer.close()
    inventory = list(writer.inventory)
    already = {
        ref["shard"]
        for r in retained
        if r["status"] == "complete"
        for ref in r["artifacts"].values()
        if ref["shard"].startswith(component + "/")
    }
    for relative in sorted(already):
        path = release / relative
        inventory.append({"path": relative, "size_bytes": path.stat().st_size, "sha256": sha(path)})
    accepted = [r for r in results if r["status"] == "complete"]
    pq.write_table(
        pa.Table.from_pylist(accepted),
        release / f"manifests/augmentations{suffix}.parquet",
        compression="zstd",
    )
    (release / f"manifests/augmentation-shards{suffix}.json").write_text(
        json.dumps(inventory, indent=2) + "\n"
    )
    report = {
        "status": "complete",
        "method": METHOD,
        "config": CONFIG,
        "eligible_training_parents": len(parents),
        "target_views": len(parents) * 2,
        "accepted_views": len(accepted),
        "excluded_views": len(results) - len(accepted),
        "covered_parents": len({r["parent_id"] for r in accepted}),
        "role_counts": dict(Counter(r["variant_role"] for r in accepted)),
        "exclusion_reasons": dict(
            Counter(r.get("reason", "") for r in results if r["status"] != "complete")
        ),
        "manifest_sha256": sha(manifest),
        "parent_manifest_sha256": sha(source_index),
        "fingerprint": fingerprint,
        "publication_state": "not approved for upload until independent scientific audit passes",
    }
    (release / f"reports/augmentation-generation{suffix}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ("config", "exclusion_reasons")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
