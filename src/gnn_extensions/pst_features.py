"""Frozen, single-antigen PST graph representations with exact input controls.

The official structure-only ESM-2-t12 checkpoint is used unchanged. Only its
contact graph varies: full 8A graph, empty graph (unary structural branch), or
None (entire structural branch disabled). No partner coordinates or labels.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import json
from pathlib import Path
import sys
import time
import types

import torch
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter as pyg_scatter, softmax as pyg_softmax

from .inner_split import digest

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("none", "empty", "graph")
REFERENCE_COMMIT = "57d9dcd8200900504a19de459450e137867262d7"
CHECKPOINT_SHA256 = "4810d9c13a1c8d6c823363e6af3d8cbd12f73985b34ffb741e05d9b0bed3823f"


def install_native_scatter_compat():
    """Process-local fallback, importing PyG before exposing the import shim.

    Only scatter_mean is executed by official PST's GIN configuration (token
    masking proportions). The extension is not installed or monkeypatched on
    disk. PyG retains its native PyTorch GIN reductions.
    """
    calls = {}

    def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
        if out is not None:
            raise NotImplementedError("Native compatibility audit requires out=None")
        calls[reduce] = calls.get(reduce, 0) + 1
        return pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)

    def mean(src, index, dim=-1, out=None, dim_size=None):
        return scatter(src, index, dim, out, dim_size, "mean")

    def add(src, index, dim=-1, out=None, dim_size=None):
        return scatter(src, index, dim, out, dim_size, "sum")

    def softmax(src, index, dim=-1, dim_size=None):
        calls["softmax"] = calls.get("softmax", 0) + 1
        return pyg_softmax(src, index, num_nodes=dim_size, dim=dim)

    shim = types.ModuleType("torch_scatter")
    shim.__spec__ = importlib.machinery.ModuleSpec("torch_scatter", loader=None)
    shim.scatter, shim.scatter_mean, shim.scatter_sum = scatter, mean, add
    shim.scatter_add, shim.scatter_softmax = add, softmax
    sys.modules["torch_scatter"] = shim
    return calls


def load_reference():
    reference = ROOT/"tmp/reference-pst"
    checkpoint = ROOT/"tmp/pretrained/pst_t12_so.pt"
    if digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("PST structure-only checkpoint SHA mismatch")
    sys.path.insert(0, str(ROOT/"tmp/pst-deps"))
    sys.path.insert(0, str(reference))
    calls = install_native_scatter_compat()
    from pst.esm2 import PST
    model, cfg = PST.from_pretrained(checkpoint, map_location="cpu", weights_only=False)
    if cfg.model.name != "esm2_t12_35M_UR50D" or cfg.model.gnn_type != "gin":
        raise ValueError("Native compatibility was audited only for official t12 GIN")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, calls


def build_antigen_graph(record, alphabet, arm):
    """Full sequence positions, missing CA isolated, BOS/EOS never connected."""
    if arm not in ARMS:
        raise ValueError(f"Unknown PST arm {arm!r}")
    sequence = record["sequence_g"]
    backbone = record["backbone_g"]
    if not isinstance(sequence, str) or backbone.shape != (len(sequence), 4, 3):
        raise ValueError("Full sequence and backbone must align")
    tokens = torch.tensor([alphabet.cls_idx] + [alphabet.get_idx(a) for a in sequence]
                          + [alphabet.eos_idx], dtype=torch.long)
    if arm == "none":
        edge_index = None
    elif arm == "empty":
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        ca = backbone[:, 1].float()
        present = torch.isfinite(ca).all(dim=-1)
        positions = torch.where(present)[0]
        observed = ca[present]
        distances = torch.cdist(observed, observed)
        adjacent = (distances < 8.) & ~torch.eye(len(observed), dtype=torch.bool)
        local_edges = adjacent.nonzero().T.contiguous()
        edge_index = positions[local_edges]+1
    return Batch.from_data_list([Data(x=tokens, edge_index=edge_index)])


def extract_record(model, record):
    indices = record["node_seqindex_g"].long()
    length = len(record["sequence_g"])
    if indices.ndim != 1 or indices.numel() == 0 or indices.min() < 0 or indices.max() >= length:
        raise ValueError("Curated node-to-SEQRES map is invalid")
    if not torch.isfinite(record["backbone_g"][indices, 1]).all():
        raise ValueError("Curated nodes require observed CA coordinates")
    result = {}
    with torch.inference_mode():
        for arm in ARMS:
            data = build_antigen_graph(record, model.alphabet, arm)
            representation = model(data, return_repr=True)
            if representation.shape != (length+2, 480) or not torch.isfinite(representation).all():
                raise ValueError("Nonfinite/misaligned frozen PST representation")
            # clone avoids retaining the full-sequence output in serialized views.
            result[arm] = representation[indices+1].float().contiguous().clone()
    return result


def replace_antigen_features(samples, features):
    """Shallow copies preserve all inputs/labels except the common x_g tensor."""
    result = []
    for sample in samples:
        value = features[sample["id"]]
        if value.shape != sample["x_g"].shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError("Frozen features do not align with curated antigen nodes")
        result.append(dict(sample, x_g=value))
    return result


def load_arm(directory, arm):
    if arm not in ARMS:
        raise ValueError("Unknown frozen feature arm")
    directory = Path(directory)
    manifest = json.loads((directory/"manifest.json").read_text())
    if not manifest["complete"] or manifest["external_confirmation_processed"]:
        raise ValueError("Partial or confirmation-exposed feature cache")
    if digest(ROOT/manifest["protocol_path"]) != manifest["protocol_sha256"]:
        raise ValueError("Feature extraction protocol changed")
    protocol = json.loads((ROOT/manifest["protocol_path"]).read_text())
    if any(digest(ROOT/path) != sha for path, sha in protocol["hashes"].items()):
        raise ValueError("Feature source changed after protocol freeze")
    values = {}
    for shard in manifest["shards"]:
        path = directory/shard["file"]
        if digest(path) != shard["sha256"]:
            raise ValueError("Feature shard checksum mismatch")
        records = torch.load(path, weights_only=True, map_location="cpu")
        if set(values) & set(records):
            raise ValueError("Duplicate frozen feature IDs")
        values.update({identifier: row[arm] for identifier, row in records.items()})
    if set(values) != set(manifest["ids"]):
        raise ValueError("Feature shards do not cover the declared cohort")
    return values, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", type=Path, default=ROOT/"data/processed/protein_backbone_inner_development.pt")
    parser.add_argument("--output", type=Path, default=ROOT/"data/processed/pst_inner_development")
    parser.add_argument("--protocol", type=Path, default=ROOT/"results/pst_inner_development_extraction_protocol.json")
    parser.add_argument("--shard-size", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists() or args.protocol.exists():
        raise FileExistsError("Refusing to replace a frozen feature extraction")
    if args.shard_size < 1:
        raise ValueError("Positive shard size required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    bundle = torch.load(args.backbones, weights_only=False, map_location="cpu")
    samples = bundle["samples"]
    backbone_manifest = ROOT/"results/protein_backbone_inner_development_manifest.json"
    metadata = json.loads(backbone_manifest.read_text())
    if metadata["cache_sha256"] != digest(args.backbones) or bundle["provenance"]["external_confirmation_processed"]:
        raise ValueError("Backbone cache hash/phase differs from its frozen provenance")
    for field, path in (("inner_cache_sha256", "data/processed/asep_surface.pt"),
                        ("inner_split_sha256", "results/asep_inner_antigen_split.json"),
                        ("external_cache_sha256", "data/processed/sabdab_temporal_surface.pt"),
                        ("external_split_sha256", "results/sabdab_temporal_split.json")):
        if bundle["provenance"][field] != digest(ROOT/path):
            raise ValueError("Backbone extraction came from a different frozen cohort")
    inner = json.loads((ROOT/"results/asep_inner_antigen_split.json").read_text())["split"]
    external = json.loads((ROOT/"results/sabdab_temporal_split.json").read_text())["split"]
    ids = inner["train"]+inner["val"]+external["dev"]
    if len(set(ids)) != len(ids) or set(samples) != set(ids) or set(samples) & set(external["test"]):
        raise ValueError("Backbone cache must exactly cover inner train/val and external DEV only")
    sources = [Path(__file__), ROOT/"src/gnn_extensions/pst_surface_experiment.py", ROOT/"tmp/pst_benchmark.py"]
    sources.extend(sorted((ROOT/"tmp/reference-pst/pst").glob("*.py")))
    sources.extend(ROOT/path for path in ("results/asep_inner_antigen_split.json", "results/sabdab_temporal_split.json",
                   "results/protein_backbone_inner_development_manifest.json", "results/pst_cpu_benchmark.json"))
    sources.extend(ROOT/"src/gnn_extensions"/name for name in ("asep_surface_models.py", "asep_surface_batch.py", "asep_batch.py",
                   "residue_fusion.py", "models.py", "asep_experiment.py", "inner_split.py", "surface_objectives.py", "ranking.py", "external_development.py"))
    sources.append(ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py")
    protocol = dict(protocol="Frozen PST single-antigen feature extraction, no outcomes or confirmation",
                    official_repo_commit=REFERENCE_COMMIT, checkpoint_sha256=CHECKPOINT_SHA256,
                    checkpoint_path="tmp/pretrained/pst_t12_so.pt", backbone_cache_sha256=digest(args.backbones),
                    ids=ids, arms=list(ARMS), dtype="float32", model_eval=True, model_frozen=True,
                    cpu_threads=1, interop_threads=1, deterministic_algorithms=True,
                    graph="Full observed CA radius<8A, no self loops/cap; full sequence indices plus BOS1; missing CA isolated; no BOS/EOS edges",
                    controls=dict(empty="[2,0] edges; all unary GIN/BatchNorm/structural QKV modules active", none="None skips entire structural branch; exact common ESM weights, small attention implementation roundoff"),
                    deviations=["Full SEQRES instead of resolved-only author example; preserves gaps and existing PLM sequence positions", "No default32-neighbor cap", "Full sequence, no truncation, including60 sequences>1022; long-context extrapolation applies equally to all arms"],
                    predeclared_training=dict(variants=list(ARMS), seeds=[7,17,27], epochs=12, dim=64, optimizer="AdamW lr.001 wd.001",
                        batch_size=8, bucket_size=128, objective="Equal-complex fine BCE+coarse BCE", runtime="CPU one thread and interop one, deterministic algorithms",
                        feature_insertion="Replace antigen x_g480 used in BOTH native25+owner-PLM point encoder and dense residue PLM projection; common199723 trainable architecture/initialization/loss unchanged; antibody512 unchanged",
                        selection="Max inner-val macroAP at1/every2/final; valF1 threshold; externalDEV41 descriptive after selection", external_confirmation_evaluated=False),
                    hashes={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
                    backbone_provenance=bundle.get("provenance", {}), shard_size=args.shard_size,
                    external_confirmation_processed=False)
    args.protocol.parent.mkdir(parents=True, exist_ok=True)
    args.protocol.write_text(json.dumps(protocol, indent=2), encoding="utf8")
    args.output.mkdir(parents=True)
    alignment = {identifier: dict(node_sequence_sha256=hashlib.sha256("".join(samples[identifier]["sequence_g"][i]
                        for i in samples[identifier]["node_seqindex_g"].tolist()).encode()).hexdigest(),
                    seqpos_sha256=hashlib.sha256(json.dumps(samples[identifier]["node_seqindex_g"].tolist(),
                        separators=(",", ":")).encode()).hexdigest()) for identifier in ids}
    manifest = dict(protocol_path=args.protocol.relative_to(ROOT).as_posix(), protocol_sha256=digest(args.protocol), ids=ids,
                    complete=False, external_confirmation_processed=False, arms=list(ARMS), shards=[], processed=0,
                    provenance=dict(alignment=alignment, backbone_cache_sha256=digest(args.backbones)))
    manifest_path = args.output/"manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Frozen extraction protocol", manifest["protocol_sha256"], "1192 IDs /3 arms", flush=True)
    model, calls = load_reference()
    started = time.perf_counter()
    for start in range(0, len(ids), args.shard_size):
        block = {identifier: extract_record(model, samples[identifier]) for identifier in ids[start:start+args.shard_size]}
        path = args.output/f"chunk-{start//args.shard_size:04d}.pt"
        torch.save(block, path)
        manifest["shards"].append(dict(file=path.name, sha256=digest(path), ids=list(block)))
        manifest["processed"] += len(block)
        manifest["seconds"] = time.perf_counter()-started
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
        print("PST extracted", manifest["processed"], "of", len(ids), "seconds", round(manifest["seconds"],1), flush=True)
    manifest["complete"] = True
    manifest["native_scatter_calls"] = calls
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
