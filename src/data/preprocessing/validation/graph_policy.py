"""Verify selective graph-policy corrections against immutable old release shards."""

import argparse
import hashlib
import json

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from data.packaging.reader import ReleaseReader
from data.paths import data_root
from data.preprocessing.sabdab2.sources import source_file
from data.preprocessing.validation.atomic_supervised import raw_coordinates, require


def verify_spatial(graph, xyz):
    edges = graph["edge_index"]
    covalent = {tuple(sorted(pair)) for pair in edges[:, graph["edge_type"] == 0].T.tolist()}
    expected = set()
    truncated = 0
    for atom, neighbors in enumerate(cKDTree(xyz).query_ball_point(xyz, 5.0)):
        eligible = [
            other
            for other in neighbors
            if other != atom and tuple(sorted((atom, other))) not in covalent
        ]
        truncated += max(0, len(eligible) - 32)
        eligible.sort(key=lambda other: (float(np.linalg.norm(xyz[atom] - xyz[other])), other))
        expected.update(tuple(sorted((atom, other))) for other in eligible[:32])
    observed = {
        tuple(pair)
        for pair in edges[:, (graph["edge_type"] == 1) & (edges[0] < edges[1])].T.tolist()
    }
    require(expected == observed, "Independent nearest-32 symmetric union differs")
    require(truncated == int(graph["truncated_directed_neighbors"]), "Neighbor truncation count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    old_manifest = release / "manifests/examples.jsonl"
    new_manifest = release / "manifests/sabdab2.jsonl"
    old = {row["example_id"]: row for line in old_manifest.open() if (row := json.loads(line))}
    new = {row["example_id"]: row for line in new_manifest.open() if (row := json.loads(line))}
    adoption = json.loads((release / "reports/graph-policy-adoption.json").read_text())
    identifiers = adoption["affected_examples_requiring_rebuild"]
    require(
        adoption["source_manifest_sha256"] == hashlib.sha256(old_manifest.read_bytes()).hexdigest(),
        "Old packaged manifest changed before selective comparison",
    )
    raw = root / "raw/sabdab2/0.2.0/extracted/splits_final"
    changes = []
    with ReleaseReader(release) as reader:
        for identifier in identifiers:
            record = new[identifier]
            require(
                record["status"] == "complete" and record["graph_policy_version"] == 2,
                "Affected example not rebuilt",
            )
            directory = release / record["artifact_dir"]
            for artifact, filename in [("labels", "labels.npz"), ("cdr", "cdr.npz")]:
                previous = reader.read_artifact(old[identifier]["artifacts"][artifact])
                with np.load(directory / filename, allow_pickle=False) as current:
                    require(set(previous) == set(current.files), f"Changed {artifact} fields")
                    require(
                        all(np.array_equal(value, current[key]) for key, value in previous.items()),
                        f"Changed {artifact} values",
                    )
            block = gemmi.cif.read_file(str(source_file(raw, identifier))).sole_block()
            for role in ["antibody", "antigen"]:
                previous = reader.read_artifact(old[identifier]["artifacts"][role])
                with np.load(directory / f"{role}.npz", allow_pickle=False) as archive:
                    current = {key: archive[key] for key in archive.files}
                dependent = {
                    "edge_index",
                    "edge_type",
                    "edge_origin",
                    "edge_distance",
                    "bond_order",
                    "truncated_directed_neighbors",
                    "ambiguous_disulfide_candidate_pairs",
                    "suppressed_disulfide_candidate_pairs",
                }
                for key in set(previous) - dependent:
                    require(
                        np.array_equal(previous[key], current[key]),
                        f"Changed atom/SASA field {key}",
                    )
                metadata = json.loads((directory / f"{role}.json").read_text())
                previous_metadata = reader.read_artifact(
                    old[identifier]["artifacts"][role + "_metadata"]
                )
                require(
                    metadata["residues"] == previous_metadata["residues"], "Changed residue mapping"
                )
                require(
                    metadata["chains"] == previous_metadata["chains"],
                    "Changed full sequence mapping",
                )
                xyz, _ = raw_coordinates(block, current, metadata)
                verify_spatial(current, xyz)
                pairs = current["ambiguous_disulfide_candidate_pairs"]
                old_edges = previous["edge_index"][:, previous["edge_origin"] == 3]
                new_edges = current["edge_index"][:, current["edge_origin"] == 3]
                removed = {tuple(edge) for edge in old_edges.T.tolist()} - {
                    tuple(edge) for edge in new_edges.T.tolist()
                }
                expected = {tuple(edge) for edge in pairs.T.tolist()} | {
                    tuple(reversed(edge)) for edge in pairs.T.tolist()
                }
                require(
                    removed == expected, "Removed covalent edges differ from preserved uncertainty"
                )
                changes.append(
                    {
                        "example_id": identifier,
                        "role": role,
                        "ambiguous_pairs": int(pairs.shape[1]),
                        "removed_directed_covalent_edges": len(removed),
                        "spatial_edges_verified": int(np.sum(current["edge_type"] == 1)),
                        "truncated_directed_neighbors": int(
                            current["truncated_directed_neighbors"]
                        ),
                    }
                )
    report = {
        "status": "passed",
        "old_packaged_manifest_sha256": adoption["source_manifest_sha256"],
        "new_build_manifest_sha256": hashlib.sha256(new_manifest.read_bytes()).hexdigest(),
        "affected_examples": len(identifiers),
        "checked_partner_graphs": len(changes),
        "preserved": [
            "all atom features and positions",
            "residue/full-sequence mappings",
            "isolated-partner SASA",
            "all contact labels and scoring masks",
            "CDR arrays",
        ],
        "independent_neighbor_policy": "5A radius; nearest32 by distance/index; symmetric union",
        "changes": changes,
    }
    (release / "reports/graph-policy-correction.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
