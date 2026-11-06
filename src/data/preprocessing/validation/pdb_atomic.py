"""Independent global-cohort and sampled atomic-science audit of PDB-REDO shards."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from data.packaging.reader import ReleaseReader
from data.paths import data_root
from data.preprocessing.structures.chemistry import column, load_templates
from data.preprocessing.structures.parse import AA
from data.preprocessing.validation.atomic_supervised import require


def exclusion_category(reason):
    patterns = [
        (
            "Unsupported or microheterogeneous residue",
            "unsupported_component_or_microheterogeneity",
        ),
        ("Implausible template bond geometry", "implausible_covalent_geometry"),
        ("Source full-chain sequence changed", "source_sequence_changed_since_index"),
        ("Conflicting explicit covalent partners", "conflicting_explicit_cysteine_connectivity"),
        ("Partner has no supported resolved atoms", "no_supported_resolved_partner_atoms"),
        ("Annotated chain not found", "annotated_chain_not_found"),
        ("Sequence mismatch", "resolved_atom_sequence_mismatch"),
        ("Unknown template atom", "unsupported_template_atom"),
        ("Element/template mismatch", "template_element_mismatch"),
        ("Duplicate atom names", "duplicate_selected_atom_names"),
        ("Non-finite coordinates", "nonfinite_coordinates"),
    ]
    for text, category in patterns:
        if text in reason:
            return category
    return "other_" + reason.split(":", 1)[0]


def inspect_graph(graph, metadata, row, templates):
    xyz = graph["positions"]
    n, nr = len(xyz), len(metadata["residues"])
    require(xyz.shape == (n, 3) and n > 0 and np.isfinite(xyz).all(), "Coordinates")
    require(np.max(np.abs(xyz.mean(axis=0))) < 0.005, "Coordinate centering")
    mapping = graph["atom_to_residue"]
    require(mapping.shape == (n,) and np.all((mapping >= 0) & (mapping < nr)), "Atom mapping")
    require(len(np.unique(mapping)) == nr, "Empty resolved residue")
    for key in [
        "atomic_numbers",
        "atom_names",
        "formal_charge",
        "aromatic",
        "experimental_b_factor",
        "occupancy",
    ]:
        require(graph[key].shape == (n,), "Atom field shape: " + key)
    require(np.all(graph["atomic_numbers"] > 1), "Hydrogen retained")
    require(np.isfinite(graph["occupancy"]).all() and np.all(graph["occupancy"] > 0), "Occupancy")
    require(np.isfinite(graph["experimental_b_factor"]).all(), "B factors")
    require(metadata["source_sha256"] == row["source_coordinate_sha256"], "Source SHA linkage")
    require(metadata["coordinate_snapshot"] == row["coordinate_snapshot"], "Snapshot linkage")
    require(metadata["frozen_sequence_id"] == row["sequence_id"], "Frozen sequence linkage")
    require(metadata["sequence_identity_verified"] is True, "Missing identity attestation")
    atoms = [{} for _ in range(nr)]
    for atom, residue_index in enumerate(mapping):
        name = str(graph["atom_names"][atom])
        require(name not in atoms[residue_index], "Duplicate residue atom")
        atoms[residue_index][name] = atom
        residue = metadata["residues"][residue_index]
        template = templates[residue["name"]]["atoms"][name]
        require(
            graph["atomic_numbers"][atom] == gemmi.Element(template["element"]).atomic_number,
            "Template element",
        )
        require(graph["formal_charge"][atom] == template["charge"], "Template charge")
        require(bool(graph["aromatic"][atom]) == template["aromatic"], "Template aromaticity")
    for chain_id, chain in metadata["chains"].items():
        require(chain["sequence_id"] == row["sequence_id"], "Parsed sequence identity")
        require(
            hashlib.sha256(chain["sequence"].encode()).hexdigest() == row["sequence_id"],
            "Sequence hash",
        )
        inverse = [-1] * len(chain["sequence"])
        for index, residue in enumerate(metadata["residues"]):
            if residue["chain_id"] != chain_id:
                continue
            position = residue["sequence_index"]
            require(0 <= position < len(inverse) and inverse[position] == -1, "Sequence map bounds")
            require(position + 1 == residue["label_seq_id"], "Sequence indexing convention")
            require(chain["sequence"][position] == residue["one_letter"], "Residue identity")
            require(residue["author_chain_id"] == row["author_chain_id"], "Author chain identity")
            inverse[position] = index
        require(chain["sequence_to_residue"] == inverse, "Inverse sequence map")
    for field in ["heavy_complete", "backbone_complete"]:
        require(graph[field].shape == (nr,), "Completeness shape")
        require(
            np.array_equal(graph[field], [r[field] for r in metadata["residues"]]),
            "Completeness metadata",
        )
    for index, residue in enumerate(metadata["residues"]):
        expected = set(templates[residue["name"]]["atoms"]) - {"OXT"}
        require(
            bool(graph["heavy_complete"][index]) == expected.issubset(atoms[index]),
            "Heavy-atom completeness",
        )
        require(
            bool(graph["backbone_complete"][index]) == {"N", "CA", "C", "O"}.issubset(atoms[index]),
            "Backbone completeness",
        )
    edges = graph["edge_index"]
    require(
        edges.ndim == 2 and edges.shape[0] == 2 and np.all((edges >= 0) & (edges < n)),
        "Edge bounds",
    )
    require(np.all(edges[0] != edges[1]), "Self edge")
    codes = edges[0].astype(np.int64) * n + edges[1]
    order = np.argsort(codes)
    ordered = codes[order]
    require(np.all(np.diff(ordered) > 0), "Duplicate edges")
    reverse = edges[1].astype(np.int64) * n + edges[0]
    positions = np.searchsorted(ordered, reverse)
    require(
        np.all(positions < len(ordered)) and np.array_equal(ordered[positions], reverse),
        "Reverse edge missing",
    )
    for key in ["edge_type", "edge_origin", "bond_order", "edge_distance"]:
        require(graph[key].shape == (edges.shape[1],), "Edge attribute shape")
        require(np.array_equal(graph[key], graph[key][order[positions]]), "Asymmetric " + key)
    covalent = graph["edge_type"] == 0
    spatial = graph["edge_type"] == 1
    require(np.all(covalent | spatial), "Unknown relation")
    require(np.isin(graph["edge_origin"][covalent], [0, 1, 2, 3]).all(), "Bond origin")
    require(np.all(graph["edge_origin"][spatial] == 4), "Spatial origin")
    require(
        np.all(graph["bond_order"][covalent] > 0) and np.all(graph["bond_order"][spatial] == 0),
        "Bond orders",
    )
    distances = np.linalg.norm(xyz[edges[0]] - xyz[edges[1]], axis=1)
    require(np.allclose(distances, graph["edge_distance"], atol=0.0005), "Edge geometry")
    require(np.all(graph["edge_distance"][spatial] <= 5.00001), "Spatial cutoff")
    require(
        np.all(
            (graph["edge_distance"][covalent] > 0.65) & (graph["edge_distance"][covalent] < 2.6)
        ),
        "Covalent geometry",
    )
    sg = (
        covalent
        & np.isin(graph["edge_origin"], [2, 3])
        & (graph["atom_names"][edges[0]] == "SG")
        & (mapping[edges[0]] != mapping[edges[1]])
    )
    require(np.bincount(edges[0, sg], minlength=n).max(initial=0) <= 1, "SG covalent valence")
    covalent_codes = set(codes[covalent].tolist())
    for residue_index, residue in enumerate(metadata["residues"]):
        for first, second, _ in templates[residue["name"]]["bonds"]:
            if first in atoms[residue_index] and second in atoms[residue_index]:
                require(
                    atoms[residue_index][first] * n + atoms[residue_index][second]
                    in covalent_codes,
                    "Missing template bond",
                )
    for kind in ["ambiguous", "suppressed"]:
        pairs = graph[kind + "_disulfide_candidate_pairs"]
        require(
            pairs.ndim == 2 and pairs.shape[0] == 2 and pairs.dtype.kind in "iu", "Candidate shape"
        )
        require(
            np.all((pairs >= 0) & (pairs < n)) and np.all(pairs[0] < pairs[1]), "Candidate bounds"
        )
        require(np.all(graph["atom_names"][pairs] == "SG"), "Candidate identity")
        candidate_codes = pairs[0].astype(np.int64) * n + pairs[1]
        require(len(np.unique(candidate_codes)) == len(candidate_codes), "Duplicate candidate")
        require(
            not any(int(code) in covalent_codes for code in candidate_codes),
            "Uncertain candidate invented as bond",
        )
        require(
            np.all(np.linalg.norm(xyz[pairs[0]] - xyz[pairs[1]], axis=1) <= 2.3001),
            "Candidate distance",
        )
        require(row[kind + "_disulfide_candidates"] == pairs.shape[1], "Candidate provenance")
    require(int(spatial.sum()) <= 64 * n, "Symmetric nearest-neighbor size")
    return {"atoms": n, "residues": nr, "edges": int(edges.shape[1])}


def raw_check(path, graph, metadata, row, neighbors):
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == row["source_coordinate_sha256"],
        "Raw source checksum",
    )
    block = gemmi.cif.read_file(str(path)).sole_block()
    names = [
        "label_asym_id",
        "label_comp_id",
        "label_entity_id",
        "type_symbol",
        "label_seq_id",
        "label_atom_id",
        "label_alt_id",
        "auth_asym_id",
        "pdbx_PDB_model_num",
        "occupancy",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    ]
    cols = {name: column(block, "_atom_site." + name) for name in names}
    source_sequences = {}
    for entity, text in zip(
        column(block, "_entity_poly.entity_id"),
        column(block, "_entity_poly.pdbx_seq_one_letter_code"),
        strict=True,
    ):
        source_sequences[entity] = "".join(
            AA.get(token[1:-1], "X") if token.startswith("(") else token.upper()
            for token in re.findall(r"\([^)]*\)|[A-Za-z]", text)
        )
    for chain in metadata["chains"].values():
        require(
            source_sequences[chain["entity_id"]] == chain["sequence"],
            "Independent raw full-entity sequence correspondence",
        )
    lookup = {}
    for index, model in enumerate(cols["pdbx_PDB_model_num"]):
        if model != cols["pdbx_PDB_model_num"][0] or cols["label_seq_id"][index] in (".", "?"):
            continue
        if (
            cols["auth_asym_id"][index] != row["author_chain_id"]
            or float(cols["occupancy"][index]) <= 0
        ):
            continue
        key = (
            cols["label_asym_id"][index],
            int(cols["label_seq_id"][index]),
            cols["label_atom_id"][index],
            cols["label_alt_id"][index],
        )
        require(key not in lookup, "Duplicate source atom")
        lookup[key] = index
    xyz = []
    for atom, residue_index in enumerate(graph["atom_to_residue"]):
        residue = metadata["residues"][residue_index]
        key = (residue["chain_id"], residue["label_seq_id"], str(graph["atom_names"][atom]))
        indices = [
            lookup[key + (alt,)] for alt in {".", "?", residue["altloc"]} if key + (alt,) in lookup
        ]
        require(len(indices) == 1, "Raw atom correspondence")
        index = indices[0]
        require(cols["label_comp_id"][index] == residue["name"], "Raw residue component")
        require(
            cols["label_entity_id"][index] == metadata["chains"][residue["chain_id"]]["entity_id"],
            "Raw entity mapping",
        )
        require(
            gemmi.Element(cols["type_symbol"][index]).atomic_number
            == graph["atomic_numbers"][atom],
            "Raw atom element",
        )
        require(
            abs(float(cols["occupancy"][index]) - graph["occupancy"][atom]) < 1e-6, "Raw occupancy"
        )
        xyz.append([float(cols[name][index]) for name in ["Cartn_x", "Cartn_y", "Cartn_z"]])
    xyz = np.asarray(xyz)
    error = float(np.max(np.abs(xyz - xyz.mean(axis=0) - graph["positions"])))
    require(
        np.array_equal((xyz - xyz.mean(axis=0)).astype(np.float32), graph["positions"]),
        "Raw centered coordinates",
    )
    if neighbors:
        edges = graph["edge_index"]
        bonds = {tuple(sorted(pair)) for pair in edges[:, graph["edge_type"] == 0].T.tolist()}
        expected = set()
        truncated = 0
        for atom, adjacent in enumerate(cKDTree(xyz).query_ball_point(xyz, 5.0)):
            eligible = [
                other
                for other in adjacent
                if other != atom and tuple(sorted((atom, other))) not in bonds
            ]
            truncated += max(0, len(eligible) - 32)
            eligible.sort(key=lambda other: (float(np.linalg.norm(xyz[atom] - xyz[other])), other))
            expected.update(tuple(sorted((atom, other))) for other in eligible[:32])
        observed = {
            tuple(pair)
            for pair in edges[:, (graph["edge_type"] == 1) & (edges[0] < edges[1])].T.tolist()
        }
        require(expected == observed, "Independent nearest-32 union")
        require(truncated == int(graph["truncated_directed_neighbors"]), "Independent truncation")
    return error


def audit_one(task):
    release, snapshot, row, source_path, raw, neighbors = task
    release = Path(release)
    try:
        with ReleaseReader(release) as reader:
            graph = reader.read_artifact(row["artifacts"]["graph"])
            metadata = reader.read_artifact(row["artifacts"]["metadata"])
        summary = inspect_graph(
            graph, metadata, row, load_templates(release.parents[1] / "raw/chemistry/ccd")
        )
        summary.update(
            chain_id=row["chain_id"],
            split=row["split"],
            raw_source_checked=raw,
            independent_neighbors_checked=neighbors,
        )
        if raw:
            summary["raw_coordinate_max_error"] = raw_check(
                release.parents[1] / "raw/pdb_redo" / ("snapshot-" + snapshot) / source_path,
                graph,
                metadata,
                row,
                neighbors,
            )
        return {"status": "passed", **summary}
    except Exception as error:
        return {
            "status": "failed",
            "chain_id": row["chain_id"],
            "reason": f"{type(error).__name__}: {error}",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    parser.add_argument("--snapshot", default="2026-11-06")
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    manifest = release / "manifests/pdb_redo.jsonl"
    eligible_path = release / "pdb_redo/splits/eligible-chains.jsonl"
    eligible = {row["chain_id"]: row for line in eligible_path.open() if (row := json.loads(line))}
    records = [json.loads(line) for line in manifest.open()]
    require(len(records) == len(eligible) == 315336, "Cohort count")
    require(len({r["chain_id"] for r in records}) == len(records), "Duplicate chain")
    require({r["chain_id"] for r in records} == set(eligible), "Frozen membership")
    build = json.loads((release / "reports/pdbredo-processing.json").read_text())
    require(build["status"] == "complete", "Graph production incomplete")
    run_path = release / "provenance/pdbredo-graph-run.json"
    run = json.loads(run_path.read_text())
    acquisition_path = root / "raw/pdb_redo" / ("snapshot-" + args.snapshot) / "acquisition.json"
    acquisition = json.loads(acquisition_path.read_text())
    require(
        acquisition["status"] == "complete" and not acquisition["missing_coordinate_files"],
        "Incomplete coordinate acquisition",
    )
    require(
        run["eligible_sha256"] == hashlib.sha256(eligible_path.read_bytes()).hexdigest(),
        "Frozen input fingerprint",
    )
    require(
        run["coordinate_acquisition_sha256"]
        == hashlib.sha256(acquisition_path.read_bytes()).hexdigest(),
        "Acquisition fingerprint",
    )
    project = Path(__file__).resolve().parents[4]
    code_paths = [
        project / "src/data/preprocessing/pdb_redo/graphs.py",
        project / "src/data/preprocessing/structures/parse.py",
        project / "src/data/preprocessing/structures/chemistry.py",
        project / "src/graphs/construction.py",
    ]
    for path in code_paths:
        require(
            run["code_sha256"][path.name] == hashlib.sha256(path.read_bytes()).hexdigest(),
            "Producer source fingerprint",
        )
    expected_fingerprint = hashlib.sha256(
        eligible_path.read_bytes()
        + acquisition_path.read_bytes()
        + b"".join(path.read_bytes() for path in code_paths)
    ).hexdigest()
    require(run["fingerprint"] == expected_fingerprint, "Complete producer fingerprint")
    chemistry_root = root / "raw/chemistry/ccd"
    ccd_path = chemistry_root / "manifest.json"
    ccd = json.loads(ccd_path.read_text())
    for name, expected in ccd["sha256"].items():
        require(
            hashlib.sha256((chemistry_root / (name + ".cif")).read_bytes()).hexdigest() == expected,
            "Pinned chemical template",
        )
    complete = []
    reasons = Counter()
    source_hashes = {}
    for row in records:
        source = eligible[row["chain_id"]]
        source_hash = row.get("source_coordinate_sha256")
        if source_hash:
            require(
                len(source_hash) == 64 and all(c in "0123456789abcdef" for c in source_hash),
                "Source checksum encoding",
            )
            previous_hash = source_hashes.setdefault(source["source_path"], source_hash)
            require(previous_hash == source_hash, "One raw source has conflicting graph hashes")
        for key in ["pdb_id", "author_chain_id", "sequence_id", "cluster", "source_split", "split"]:
            require(row[key] == source[key], "Frozen identity/split field: " + key)
        require(row["parent_id"] == row["chain_id"], "Parent chain lineage")
        if row["status"] == "complete":
            require(row["graph_policy_version"] == 2, "Stale graph policy")
            require(row["actual_source_sequence_ids"] == [row["sequence_id"]], "Identity guard")
            require(row["coordinate_snapshot"] == "snapshot-" + args.snapshot, "Snapshot field")
            require(len(row["source_coordinate_sha256"]) == 64, "Source SHA format")
            for kind, flag in [
                ("ambiguous", "ambiguous_disulfide_candidates_not_assigned"),
                ("suppressed", "disulfide_candidates_suppressed_by_explicit_connectivity"),
            ]:
                require(
                    (flag in row["quality_flags"]) == (row[kind + "_disulfide_candidates"] > 0),
                    "Uncertainty flag provenance",
                )
            complete.append(row)
        else:
            require(row["status"] == "excluded" and bool(row["reason"]), "Exclusion reason")
            reasons[exclusion_category(row["reason"])] += 1
    require(
        len(complete) == build["processed_chains"]
        and len(records) - len(complete) == build["excluded_chains"],
        "Processing accounting",
    )

    paths = {row["source_path"] for row in eligible.values()}
    missing_hashes = paths - set(source_hashes)
    for relative in sorted(missing_hashes):
        raw_path = root / "raw/pdb_redo" / ("snapshot-" + args.snapshot) / relative
        with raw_path.open("rb") as stream:
            source_hashes[relative] = hashlib.file_digest(stream, "sha256").hexdigest()
    require(len(source_hashes) == acquisition["expected_coordinate_files"], "Source hash inventory")
    inventory = release / "provenance/pdbredo-source-hashes.jsonl"
    inventory.write_text(
        "".join(
            json.dumps(
                {
                    "path": relative,
                    "sha256": source_hashes[relative],
                    "coordinate_snapshot": "snapshot-" + args.snapshot,
                    "computed_after_producer_read_failure": relative in missing_hashes,
                }
            )
            + "\n"
            for relative in sorted(source_hashes)
        )
    )

    def rank(row):
        return hashlib.sha256((row["chain_id"] + ":pdb-atomic-v1").encode()).hexdigest()

    selected = {}
    for split in ["train", "validation", "test"]:
        group = [r for r in complete if r["split"] == split]
        for row in sorted(group, key=rank)[: math.ceil(args.sample_size / 3)]:
            selected[row["chain_id"]] = row
        for row in sorted(group, key=lambda r: r["length"], reverse=True)[:10]:
            selected[row["chain_id"]] = row
    for kind in ["ambiguous", "suppressed"]:
        for row in sorted((r for r in complete if r[kind + "_disulfide_candidates"] > 0), key=rank)[
            :50
        ]:
            selected[row["chain_id"]] = row
    ordered = sorted(selected.values(), key=rank)
    raw_ids = {r["chain_id"] for r in ordered[:90]}
    raw_ids.update(
        r["chain_id"] for r in sorted(ordered, key=lambda r: r["length"], reverse=True)[:10]
    )
    neighbor_ids = {r["chain_id"] for r in ordered[:30]}
    neighbor_ids.update(
        r["chain_id"] for r in sorted(ordered, key=lambda r: r["length"], reverse=True)[:5]
    )
    tasks = [
        (
            str(release),
            args.snapshot,
            row,
            eligible[row["chain_id"]]["source_path"],
            row["chain_id"] in raw_ids,
            row["chain_id"] in neighbor_ids,
        )
        for row in ordered
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(audit_one, tasks), 1):
            results.append(result)
            if index % 100 == 0:
                print(index, "scientific graph samples checked", flush=True)
    failures = [result for result in results if result["status"] != "passed"]
    report = {
        "status": "passed" if not failures else "failed",
        "manifest_path": manifest.relative_to(release).as_posix(),
        "audit_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "eligible_manifest_sha256": hashlib.sha256(eligible_path.read_bytes()).hexdigest(),
        "producer_run_sha256": hashlib.sha256(run_path.read_bytes()).hexdigest(),
        "coordinate_acquisition_sha256": hashlib.sha256(acquisition_path.read_bytes()).hexdigest(),
        "raw_source_inventory_path": inventory.relative_to(release).as_posix(),
        "raw_source_inventory_sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
        "unique_coordinate_sources": len(source_hashes),
        "source_hashes_computed_after_read_failure": len(missing_hashes),
        "eligible_candidates": len(eligible),
        "manifest_rows": len(records),
        "complete_graphs": len(complete),
        "quarantined_chains": len(records) - len(complete),
        "split_counts": dict(Counter(r["split"] for r in complete)),
        "exclusion_categories": dict(reasons),
        "sampled_graphs": len(results),
        "sampled_raw_sources": len(raw_ids),
        "independent_neighbor_samples": len(neighbor_ids),
        "failures": failures,
        "samples": results,
        "limits": [
            "Every cohort identity, split and guard field was checked.",
            "Atomic arrays, chemistry and raw correspondence are stratified sampled checks.",
            "Shard checksum and Parquet integrity are verified separately.",
            "Literature-aligned preprocessing does not demonstrate trained-model SOTA.",
        ],
    }
    (release / "reports/pdbredo-scientific-audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2), flush=True)
    if failures:
        raise ValueError("Independent PDB atomic scientific audit found failures")


if __name__ == "__main__":
    main()
