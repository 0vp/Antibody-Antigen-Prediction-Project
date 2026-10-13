"""Independent source/metadata audit of the frozen PST component experiment.

No PST or task model is loaded, no feature outputs are inspected, and no
confirmation examples are analyzed. Radius/length diagnostics use TRAIN only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from scipy.spatial import cKDTree

from .inner_split import digest

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/pst_independent_audit.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to replace an independent audit")
    torch.set_num_threads(1)
    protocol_path = ROOT/"results/pst_inner_development_extraction_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    backbone_manifest_path = ROOT/"results/protein_backbone_inner_development_manifest.json"
    metadata = json.loads(backbone_manifest_path.read_text())
    backbone_path = ROOT/"data/processed/protein_backbone_inner_development.pt"
    assert digest(backbone_path) == metadata["cache_sha256"] == protocol["backbone_cache_sha256"]
    inner_path = ROOT/"results/asep_inner_antigen_split.json"
    external_path = ROOT/"results/sabdab_temporal_split.json"
    inner = json.loads(inner_path.read_text())["split"]
    external = json.loads(external_path.read_text())["split"]
    allowed = inner["train"]+inner["val"]+external["dev"]
    bundle = torch.load(backbone_path, weights_only=False, map_location="cpu")
    assert set(bundle["samples"]) == set(allowed) == set(protocol["ids"])
    assert not set(bundle["samples"]) & set(external["test"])
    assert bundle["provenance"]["external_confirmation_processed"] is False
    assert all(set(record) == {"sequence_g", "backbone_g", "node_seqindex_g", "ca_alignment_error"}
               for record in bundle["samples"].values())
    source_checks = {path: digest(ROOT/path) == sha for path, sha in protocol["hashes"].items()}
    backbone_source_checks = {path: digest(path) == sha for path, sha in metadata["sources"].items()}
    assert all(source_checks.values()) and all(backbone_source_checks.values())
    repository = ROOT/"tmp/reference-pst"
    commit = subprocess.run(["git", "-C", str(repository), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    clean = subprocess.run(["git", "-C", str(repository), "status", "--short"], capture_output=True, text=True, check=True).stdout.strip() == ""
    assert commit == protocol["official_repo_commit"] and clean
    checkpoint = ROOT/protocol["checkpoint_path"]
    assert digest(checkpoint) == protocol["checkpoint_sha256"]
    benchmark_path = ROOT/"results/pst_cpu_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text())
    assert benchmark["checkpoint"]["sha256"] == protocol["checkpoint_sha256"]
    assert benchmark["audit_assertions_passed"] and not benchmark["common_sequence_tensor_mismatches"]
    rows = []
    noncanonical = Counter()
    for identifier in sorted(inner["train"]):
        record = bundle["samples"][identifier]
        sequence, backbone = record["sequence_g"], record["backbone_g"].numpy()
        selected = record["node_seqindex_g"].numpy()
        assert backbone.shape == (len(sequence), 4, 3)
        assert len(set(selected.tolist())) == len(selected)
        assert selected.min() >= 0 and selected.max() < len(sequence)
        present = np.isfinite(backbone[:, 1]).all(1)
        assert present[selected].all()
        ca = backbone[present, 1].astype(np.float64)
        # cKDTree prefilter, followed by a strict<8A test in float64. These
        # statistics are descriptive, not an exact float32 boundary replay.
        neighbors = cKDTree(ca).query_ball_point(ca, r=8., workers=1)
        degree = np.asarray([sum(j != i and np.linalg.norm(ca[j]-ca[i]) < 8. for j in local)
                             for i, local in enumerate(neighbors)], dtype=np.int64)
        unknown = Counter(a for a in sequence if a not in "ACDEFGHIKLMNPQRSTVWY")
        noncanonical.update(unknown)
        rows.append(dict(id=identifier, full_sequence_residues=len(sequence), observed_ca_residues=int(present.sum()),
            missing_ca_tokens=int((~present).sum()), selected_surface_nodes=len(selected),
            long_context_over1022_residues=len(sequence) > 1022, noncanonical_tokens=dict(unknown),
            directed_radius8_edges=int(degree.sum()), maximum_degree=int(degree.max()),
            nodes_above32_neighbors=int((degree > 32).sum()),
            edges_beyond32_neighbor_cap=int(np.maximum(degree-32, 0).sum()),
            ca_alignment_error_angstrom=record["ca_alignment_error"]))
    totals = {name: sum(row[name] for row in rows) for name in ("full_sequence_residues", "observed_ca_residues",
        "missing_ca_tokens", "selected_surface_nodes", "directed_radius8_edges", "nodes_above32_neighbors", "edges_beyond32_neighbor_cap")}
    totals.update(complexes=len(rows), complexes_with_missing_ca=sum(row["missing_ca_tokens"] > 0 for row in rows),
        complexes_over1022_residues=sum(row["long_context_over1022_residues"] for row in rows),
        maximum_full_sequence_length=max(row["full_sequence_residues"] for row in rows),
        complexes_with_degree_over32=sum(row["nodes_above32_neighbors"] > 0 for row in rows),
        maximum_radius8_degree=max(row["maximum_degree"] for row in rows),
        noncanonical_token_counts=dict(noncanonical),
        maximum_saved_ca_alignment_error_angstrom=max(row["ca_alignment_error_angstrom"] for row in rows),
        radius8_edges_removed_by32cap_fraction=totals["edges_beyond32_neighbor_cap"]/totals["directed_radius8_edges"])
    # Check the actual project graph builder on a dense synthetic fixture:
    # guarantees no hidden default32cap without loading a model/checkpoint.
    import esm
    from .pst_features import ARMS, build_antigen_graph
    positions = torch.arange(40, dtype=torch.float32)*.01
    backbone = torch.zeros(40, 4, 3)
    backbone[:, 1, 0] = positions
    fixture = dict(sequence_g="A"*40, backbone_g=backbone, node_seqindex_g=torch.arange(40))
    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    graphs = {arm: build_antigen_graph(fixture, alphabet, arm) for arm in ARMS}
    graph = graphs["graph"]
    assert graphs["none"].edge_index is None and graphs["empty"].edge_index.shape == (2, 0)
    assert graph.edge_index.shape == (2, 40*39)
    assert not (graph.edge_index[0] == graph.edge_index[1]).any()
    assert graph.edge_index.min() == 1 and graph.edge_index.max() == 40
    result = dict(protocol="Independent read-only PST source and label-free INNERTRAIN metadata audit; no feature outputs, task model calls or confirmation inputs analyzed",
        blocking_findings=[], checkpoint_sha256=digest(checkpoint), official_repo_commit=commit, official_worktree_clean=clean,
        extraction_protocol_sha256=digest(protocol_path), exact_cohort_counts=dict(inner_train=len(inner["train"]),
            inner_val=len(inner["val"]), external_development=len(external["dev"]), confirmation_records=0),
        source_hash_checks=source_checks, backbone_source_hash_checks=backbone_source_checks,
        backbone_schema_has_only_single_antigen_sequence_coordinates_mapping_and_alignment=True,
        train_geometry=totals, train_geometry_rows=rows,
        geometry_statistics_method="Float64 Euclidean strict<8A own-CA pairs via cKDTree, both directions, no self loops; not exact float32 boundary replay",
        synthetic_graph_check=dict(nodes=40, directed_edges=40*39, maximum_degree=39, no_self_or_BOS_EOS_edges=True,
                                   none_and_empty_distinct=True, outcome="passed"),
        recorded_official_benchmark={name: benchmark[name] for name in ("common_sequence_tensor_count",
            "common_sequence_tensor_mismatches", "gnn_disabled_vs_ESM_max_abs", "gnn_disabled_vs_ESM_mean_abs",
            "gnn_enabled_vs_empty_edges_mean_abs", "empty_edges_vs_disabled_mean_abs", "zero_structural_projection_vs_disabled_max_abs",
            "deterministic_repeat_max_abs", "edge_order_permutation_max_abs", "rigid_output_max_abs", "batched_vs_single_max_abs")},
        control_interpretation={
            "none":"edge_index=None skips the entire two-layer GIN/BatchNorm/structural QKV branch in each attention layer; same frozen ESM tensors. Attention implementation roundoff prevents a bitwise claim against fair-esm.",
            "empty":"edge_index[2,0] still applies learned GIN self terms, MLPs, BatchNorm running statistics and QKV projections. It is a frozen unary-transform control, not the original ESM.",
            "graph":"Same learned frozen branches as empty, adding neighbor sums from full own-antigen observed-CA radius<8A adjacency.",
            "stronger_topology_comparison":"graph-minus-empty isolates availability of spatial graph neighbors while retaining branch weights and downstream trainable architecture.",
            "downstream":"All arms replace only x_g480 in BOTH owner-point and dense fine paths, with the identical199723parameter baseline, seed resets, minibatch scheduling, BCE objective and INNER-val checkpoint/threshold rules."},
        reproducibility_and_scope=[
            "All checked immediate/frozen backbone source hashes currently match. The extraction consumer checks shard SHA/ID coverage/protocol hashes and rejects incomplete or confirmation-exposed caches.",
            "Full SEQRES with isolated missing-CA tokens preserves original PLM positions; the author's example instead uses resolved CA-residue tokens. This is a declared adaptation shared across all three arms.",
            "The uncapped radius graph follows the paper's graph description. The official example calls radius_graph with its default32neighbor cap, so it is not an exact example-script reproduction.",
            "Sequences beyond1022residues are retained without truncation. Rotary attention permits execution but does not prove calibrated generalization beyond pretraining crop1024tokens.",
            "No antibody positions, crosspartner distances, contact edges, epitope labels or label-derived sampling enter frozen features. Missing-CA residues retain sequence/self-branch representations and global attention; they are not zeroed or removed.",
            "Structural BatchNorm layers are in eval mode, using pretrained running statistics. Extraction is one antigen per batch; saved benchmark confirms batch isolation on the author example.",
            "A new2025PDB complex may contain a protein whose sequence and AlphaFold structure already occurred in SwissProt/ESM pretraining. Temporal PDB novelty does not establish foundation-pretraining protein independence.",
            "PSTpaper was posted2024-01-26 and official pretrained URL code changed2024-01-25. The exact downloaded checkpoint's training/creation timestamp is not authenticated by its SHA; no stronger age claim is made.",
            "Graph controls establish implementation and feature intervention, not epitope predictive gains. All DEV outcomes remain exploratory after adaptive candidate search."],
        plausible_project_contributions_if_supported=[
            "Adapt frozen graph-conditioned PLM representations to antibody-conditioned coarse/fine epitope prediction while preserving feature dimension and downstream trainable capacity.",
            "Use shared-checkpoint None/empty/full-graph interventions to distinguish original sequence representations, learned unary adapter effects and actual spatial neighbor aggregation.",
            "Analyze representation effects by sparse-surface ownership and contextual-node availability with fixed geometric groups and explicit no-positive eligibility. These are project analyses, not novel PST architecture or causal conclusions without results."],
        reported_tests="Research agent reports eight test_pst_features tests passed; this audit additionally executes a dense40node graph fixture without model inference.",
        primary_sources=["https://arxiv.org/html/2401.14819v1", "https://github.com/BorgwardtLab/PST",
            "https://api.github.com/repos/BorgwardtLab/PST/commits?path=pst%2Fesm2.py&per_page=5"],
        audit_source_sha256=digest(__file__), backbone_cache_sha256=digest(backbone_path),
        backbone_manifest_sha256=digest(backbone_manifest_path), benchmark_sha256=digest(benchmark_path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(dict(output=str(args.output), sha256=digest(args.output), train_geometry=totals), indent=2), flush=True)


if __name__ == "__main__":
    main()
