"""Frozen GearNet port/source-equation parity on five TRAIN antigens only.

The graph neighborhoods use an isolated official torch-cluster CPU wheel in
Python3.10. Feature inference remains native PyG/PyTorch in the project runtime.
No task model, labels, development or confirmation examples are evaluated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from .gearnet_pyg import GearNetEdge, build_graph, compact_record, spatial_line_graph
from .gearnet_reference_equations import reference_graph, reference_model
from .inner_split import digest

ROOT = Path(__file__).resolve().parents[2]
WEIGHT_SHA = "6dc11e2db6eff3c90f90672af227c647125adb7476de18a2bb860457bdb598ec"


def difference(expected, actual):
    torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
    delta = (expected-actual).abs()
    return dict(maximum_absolute=float(delta.max()), mean_absolute=float(delta.mean()))


def edge_set(edges):
    return set(map(tuple, edges.T.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=ROOT/"tmp/gearnet_parity")
    parser.add_argument("--output", type=Path, default=ROOT/"results/gearnet_encoder_parity.json")
    args = parser.parse_args()
    if args.output.exists() or args.work_dir.exists():
        raise FileExistsError("Refusing to replace a parity record/work directory")
    torch.set_num_threads(1)
    backbone_path = ROOT/"data/processed/protein_backbone_inner_development.pt"
    inner_path = ROOT/"results/asep_inner_antigen_split.json"
    train = json.loads(inner_path.read_text())["split"]["train"]
    bundle = torch.load(backbone_path, weights_only=False, map_location="cpu")
    records = bundle["samples"]
    cap_rows, full_nodes, affected_nodes = [], 0, 0
    for identifier in sorted(train):
        ca = compact_record(records[identifier])["positions"].numpy()
        degree = cKDTree(ca).query_ball_point(ca, 10., workers=1, return_length=True)-1
        over = int((degree > 32).sum())
        cap_rows.append(dict(id=identifier, observed_ca_nodes=len(ca), nodes_over32=over, maximum_degree=int(degree.max())))
        full_nodes += len(ca)
        affected_nodes += over
    affected_ids = sorted(row["id"] for row in cap_rows if row["nodes_over32"])
    selected = sorted(train)[:4]
    selected.append(next(identifier for identifier in affected_ids if identifier not in selected))
    assert len(set(selected)) == 5 and set(selected) <= set(train)
    compact = {identifier: compact_record(records[identifier]) for identifier in selected}
    del records, bundle
    generator = torch.Generator().manual_seed(20261014)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    translation = torch.tensor([17., -8., 4.])
    payload = {}
    for identifier, record in compact.items():
        payload[identifier] = record["positions"]
        payload[identifier+"/rigid"] = record["positions"]@rotation+translation
    payload["synthetic_dense40"] = torch.randn(40, 3, generator=generator)*.3
    payload["synthetic_dense40/rigid"] = payload["synthetic_dense40"]@rotation+translation
    args.work_dir.mkdir(parents=True)
    input_path, neighbor_path = args.work_dir/"coordinates.pt", args.work_dir/"native_neighbors.pt"
    torch.save(payload, input_path)
    oracle_path = ROOT/"src/gnn_extensions/gearnet_neighbor_oracle.py"
    # Ignore the parent managed3.12 runtime's PYTHONHOME/PYTHONPATH variables.
    subprocess.run(["py", "-3.10", "-E", str(oracle_path), "--input", str(input_path), "--output", str(neighbor_path)], check=True)
    neighbor_bundle = torch.load(neighbor_path, weights_only=True, map_location="cpu")
    neighbors = neighbor_bundle["samples"]
    weights = ROOT/"tmp/pretrained/mc_gearnet_edge.pth"
    assert digest(weights) == WEIGHT_SHA
    state = torch.load(weights, weights_only=True, map_location="cpu")
    model = GearNetEdge().eval().requires_grad_(False)
    model.load_state_dict(state, strict=True)
    rows = []
    with torch.inference_mode():
        for identifier in selected:
            record, native = compact[identifier], neighbors[identifier]
            graph = build_graph(record["sequence"], record["positions"], native["radius"], native["knn"])
            namespace, source_graph = reference_graph(graph, native["radius"], native["knn"])
            assert torch.equal(graph.edge_list, source_graph.edge_list)
            assert torch.equal(graph.edge_feature, source_graph.edge_feature)
            line, source_line = spatial_line_graph(graph), namespace["SpatialLineGraph"](8)(source_graph)
            assert torch.equal(line.edge_list, source_line.edge_list) and torch.equal(line.node_feature, source_line.node_feature)
            source_model = reference_model(namespace).eval().requires_grad_(False)
            source_model.load_state_dict(state, strict=True)
            source_nodes, source_edges = [], []
            for layer in source_model.batch_norms:
                layer.register_forward_hook(lambda _, inputs, output: source_nodes.append(output))
            for layer in source_model.edge_layers:
                layer.register_forward_hook(lambda _, inputs, output: source_edges.append(output))
            started = time.perf_counter()
            expected = source_model(source_graph, source_graph.node_feature)["node_feature"]
            source_seconds = time.perf_counter()-started
            started = time.perf_counter()
            actual, states = model(graph, return_states=True)
            port_seconds = time.perf_counter()-started
            layers = [dict(layer=number, node=difference(a, node), edge=difference(b, edge))
                      for number, ((node, edge), a, b) in enumerate(zip(states, source_nodes, source_edges), 1)]
            repeats = []
            for _ in range(2):
                started = time.perf_counter()
                repeated = model(graph)
                repeats.append(time.perf_counter()-started)
                assert torch.equal(actual, repeated)
            selected_features = actual[record["selected_compact"]]
            transformed = neighbors[identifier+"/rigid"]
            rigid_graph = build_graph(record["sequence"], payload[identifier+"/rigid"], transformed["radius"], transformed["knn"])
            rigid_features = model(rigid_graph)[record["selected_compact"]]
            row = dict(id=identifier, observed_ca_nodes=graph.num_node, selected_surface_nodes=len(selected_features),
                graph_edges=graph.num_edge, line_graph_edges=line.num_edge, source_graph_and_line_exact=True,
                all138_state_keys_loaded=True, layers=layers, full_node=difference(expected, actual),
                selected_node=difference(expected[record["selected_compact"]], selected_features),
                feature_dimension=actual.shape[-1], port_seconds=port_seconds, repeated_port_seconds=repeats,
                median_port_seconds=float(np.median([port_seconds]+repeats)), source_seconds=source_seconds,
                rigid=dict(radius_edge_set_equal=edge_set(native["radius"]) == edge_set(transformed["radius"]),
                    knn_edge_set_equal=edge_set(native["knn"]) == edge_set(transformed["knn"]),
                    selected_feature_max_abs=float((selected_features-rigid_features).abs().max()),
                    selected_feature_mean_abs=float((selected_features-rigid_features).abs().mean())))
            rows.append(row)
            print(identifier, "nodes", graph.num_node, "edges", graph.num_edge, "line", line.num_edge,
                  "seconds", round(row["median_port_seconds"], 3), "parity", row["full_node"]["maximum_absolute"], flush=True)
            del source_model, source_nodes, source_edges, states, expected, actual, graph, line, source_graph, source_line
    synthetic = dict(radius_edge_set_equal=edge_set(neighbors["synthetic_dense40"]["radius"]) == edge_set(neighbors["synthetic_dense40/rigid"]["radius"]),
        knn_edge_set_equal=edge_set(neighbors["synthetic_dense40"]["knn"]) == edge_set(neighbors["synthetic_dense40/rigid"]["knn"]))
    paths = [Path(__file__), ROOT/"src/gnn_extensions/gearnet_pyg.py", oracle_path,
        ROOT/"src/gnn_extensions/gearnet_reference_equations.py", ROOT/"tests/test_gearnet_pyg.py", weights,
        ROOT/"tmp/reference-gearnet/config/pretrain/mc_gearnet_edge.yaml",
        ROOT/"tmp/reference-torchdrug/torchdrug/models/gearnet.py", ROOT/"tmp/reference-torchdrug/torchdrug/layers/conv.py",
        ROOT/"tmp/reference-torchdrug/torchdrug/layers/geometry/function.py", ROOT/"tmp/reference-torchdrug/torchdrug/layers/geometry/graph.py",
        ROOT/"tmp/reference-torchdrug/torchdrug/data/graph.py", ROOT/"tmp/reference-torchdrug/torchdrug/data/protein.py",
        ROOT/"tmp/reference-torchdrug/torchdrug/data/feature.py", ROOT/"tmp/reference-torchdrug/setup.py",
        ROOT/"tmp/pretrained/torch_cluster-1.6.3+pt21cu118-cp310-cp310-win_amd64.whl",
        ROOT/"tmp/reference-torch-cluster/csrc/cpu/radius_cpu.cpp", ROOT/"tmp/reference-torch-cluster/csrc/cpu/knn_cpu.cpp"]
    result = dict(protocol="Optional frozen GearNet-Edge PyG port/source-equation parity; fiveTRAINantigens only; no task fits orDEV/confirmation evaluation",
        native_runtime=dict(torch=torch.__version__, threads=1, device="cpu"), neighbor_runtime=neighbor_bundle["runtime"],
        weight_sha256=digest(weights), weight_tensor_count=len(state), weight_parameters_and_buffers=sum(t.numel() for t in state.values()),
        checkpoint_bytes=weights.stat().st_size, train_ids=selected,
        selection="First4lexicographicINNERTRAINIDs plus firstadditionallexicographicTRAINexample with >32radius10neighbors; chosen by geometry only",
        cap_diagnostic=dict(training_complexes=len(train), observed_ca_nodes=full_nodes, nodes_over32=affected_nodes,
            complexes_over32=len(affected_ids), maximum_degree=max(r["maximum_degree"] for r in cap_rows), rows=cap_rows),
        geometry_policy="Official torch-cluster1.6.3CPU r10max_num_neighbors32andk10 kernels; original raw CA order. Filter |compact_residue_delta|<5 AFTER neighborhood construction, preserve edge order/duplicates and sequential self loops.",
        indexing_policy="Compact observed CA residues, matching AlphaCarbonNode.subresidue behavior; map outputs back through original fullSEQRES positions. Missing CA positions excluded, no selected node imputation or example exclusion.",
        feature_channels="Node21: GASPVTCILNDQKEMHFRYW+unknown(last0forcanonical). Edge59:sourceAA20,targetAA20,relation7,clippedabscompactseqdelta11,CA distance1. Relations0..4=offset-2..2,5radius,6kNN; line relations8anglebins.",
        source_equation_scope="Unmodified official class bodies executed from pinned source AST; minimal graph/native scatter/safe sparse-constructor/parameter-free readout facilities. Independent native neighbor kernels, but not a full installedTorchDrug/runtime comparison.",
        real_training=rows, synthetic_dense40_rigid=synthetic,
        tolerance=dict(float32_atol=1e-5, float32_rtol=1e-5, float64_gradient_atol=1e-9, float64_gradient_rtol=1e-9),
        tests="Fivefocused tests passed, including source graph/features/line topology, all6pretrained layers, strict state keys, nativePyG fused propagation, float64 gradients and missingCA mapping.",
        caveats=["Official CPU radius cap uses unsorted KD-tree matches, not nearest32. Rotating capped neighborhoods can change selected edges; exact source fidelity does not guarantee rigid invariance of that selection.",
            "kNN distance ties and float32 threshold/angle-bin boundaries can change under finite-precision transforms. Source and port agree given identical ordered graph inputs.",
            "RawPDB-resolved compact residue indexing differs from preserving fullSEQRES gap distances. This is explicit and requires matched controls in any future task fit.",
            "CPU timings from five geometry-selected training examples are a feasibility sample, not an all1192runtime guarantee.",
            "No feature extraction for1192examples, no task training/evaluation, and no102confirmation data accessed."],
        backbone_cache_sha256=digest(backbone_path), inner_split_sha256=digest(inner_path),
        coordinates_payload_sha256=digest(input_path), native_neighbors_sha256=digest(neighbor_path),
        source_sha256={str(path.relative_to(ROOT)): digest(path) for path in paths})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print("Saved", args.output, "SHA256", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
