"""Load official AsEP residue graphs, preserving the published split and masks.

The archive is a trusted dataset release (not an arbitrary model checkpoint).
It uses old torch/numpy serialization, so raw graph loading requires
``weights_only=False``. Only curated within-protein adjacency is a model input;
cross-protein contact edges and derived interface labels stay under ``labels``.
No complex pose, cross-protein distances, or label statistics enter the inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from torch.nn import functional as F

AA = "ACDEFGHIKLMNPQRSTVWY"
DATASET_URL = "https://zenodo.org/records/11495514"
SOURCE_URL = "https://github.com/biochunan/AsEP-dataset"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def contained_path(root: Path, member_name: str) -> Path:
    """Reject archive traversal, absolute paths and Windows alternate streams."""
    root = root.resolve()
    member = Path(member_name.replace("\\", "/"))
    if member.is_absolute() or member.drive or ":" in member_name:
        raise ValueError(f"Unsafe archive member: {member_name!r}")
    path = (root / member).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Archive member escapes root: {member_name!r}")
    return path


def copy_exclusive(source: BinaryIO, target: Path, size: int) -> None:
    """Create a new file; on resumed extraction verify rather than overwrite."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not target.is_file() or target.stat().st_size != size:
            raise ValueError(f"Existing extraction target differs: {target}")
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != sha256(target):
            raise ValueError(f"Existing extraction target content differs: {target}")
        return
    with target.open("xb") as output:
        shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    if target.stat().st_size != size:
        raise ValueError(f"Incomplete extracted file: {target}")


def extract_dataset(archive: Path, destination: Path) -> Path:
    """Extract only graph tensors, split and IDs; leave structure archive intact.

    Every resolved target is checked against the intended extraction root. Links
    and nonregular archive entries are rejected. Existing files are verified and
    never replaced. The archive itself and the earlier pilot data stay intact.
    """
    destination = destination.resolve()
    marker = destination / "extraction.json"
    archive_hash = sha256(archive)
    if marker.exists():
        prior = json.loads(marker.read_text())
        if prior["archive_sha256"] != archive_hash:
            raise ValueError("Extraction root belongs to a different archive")
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    wanted = {"asepv1-AbDb-IDs.txt", "split_dict.pt", "asepv1_interim_graphs.tar.gz"}
    extracted = []
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            contained_path(destination, member.filename)
            if member.is_dir() or Path(member.filename).name not in wanted:
                continue
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Archive links are unsupported")
            target = contained_path(destination, member.filename)
            print("extracting", member.filename, member.file_size, flush=True)
            with zipped.open(member) as stream:
                copy_exclusive(stream, target, member.file_size)
            extracted.append(target)
    if {path.name for path in extracted} != wanted:
        raise ValueError(f"Missing required files in release: {wanted}")
    graph_archive = next(path for path in extracted if path.name.endswith(".tar.gz"))
    graph_root = graph_archive.parent
    with tarfile.open(graph_archive, "r:gz") as tar:
        for i, member in enumerate(tar):
            target = contained_path(graph_root, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported tar member: {member.name}")
            with tar.extractfile(member) as stream:
                copy_exclusive(stream, target, member.size)
            if i % 200 == 0:
                print("graph archive members", i, flush=True)
    marker.write_text(json.dumps({"archive_sha256": archive_hash,
                                 "graph_archive_sha256": sha256(graph_archive),
                                 "source": DATASET_URL}, indent=2))
    return destination


def model_inputs(sample: dict) -> dict:
    """Explicit allow-list: supervision cannot leak into model calls."""
    return {key: sample[key] for key in (
        "x_b", "x_g", "onehot_b", "onehot_g", "edge_index_b", "edge_index_g"
    )}


def _onehot(sequence: str) -> torch.Tensor:
    lookup = {amino: i for i, amino in enumerate(AA)}
    indices = torch.tensor([lookup[amino] for amino in sequence], dtype=torch.long)
    return F.one_hot(indices, num_classes=20).float()


def _masked_features(raw: dict, partner: str, model: str, sequence: str,
                     mask_key: str, expected_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    mask = torch.as_tensor(np.asarray(raw["mapping"][partner][mask_key]).astype(bool))
    embedding = raw["embedding"][partner][model].detach().float().cpu()
    if len(sequence) != len(mask) or embedding.shape != (len(mask), expected_dim):
        raise ValueError(f"Unexpected {partner} sequence/embedding/mask shape")
    features, onehot = embedding[mask].contiguous(), _onehot(sequence)[mask].contiguous()
    if not torch.isfinite(features).all():
        raise ValueError(f"Nonfinite {partner} pretrained features")
    return features, onehot


def convert_graph(raw: dict, identifier: str) -> dict:
    """Mirror AsEP's official sequence masking and sparse adjacency conversion."""
    ab_seq = raw["seqres"]["ab"]["H"] + raw["seqres"]["ab"]["L"]
    ag_sequences = list(raw["seqres"]["ag"].values())
    if len(ag_sequences) != 1:
        raise ValueError("Expected official single-chain antigen")
    x_b, onehot_b = _masked_features(raw, "ab", "igfold", ab_seq, "seqres2cdr", 512)
    x_g, onehot_g = _masked_features(raw, "ag", "esm2", ag_sequences[0], "seqres2surf", 480)
    nb, ng = len(x_b), len(x_g)
    if nb < 1 or ng < 1:
        raise ValueError("Empty protein graph")
    edges = {key: raw["edges"][key].coalesce().indices().long().cpu().contiguous()
             for key in ("ab", "ag", "bipartite")}
    for key, sizes in (("ab", (nb, nb)), ("ag", (ng, ng)), ("bipartite", (nb, ng))):
        edge = edges[key]
        if edge.ndim != 2 or edge.shape[0] != 2:
            raise ValueError(f"Bad edge tensor: {identifier}/{key}")
        if edge.numel() and ((edge < 0).any() or any((edge[i] >= size).any() for i, size in enumerate(sizes))):
            raise ValueError(f"Edge outside masked node range: {identifier}/{key}")
    y_b, y_g = torch.zeros(nb), torch.zeros(ng)
    y_b[edges["bipartite"][0].unique()] = 1
    y_g[edges["bipartite"][1].unique()] = 1
    return {"id": identifier, "x_b": x_b, "x_g": x_g,
            "onehot_b": onehot_b, "onehot_g": onehot_g,
            "edge_index_b": edges["ab"], "edge_index_g": edges["ag"],
            "labels": {"y_b": y_b, "y_g": y_g, "edge_index_bg": edges["bipartite"]}}


def prepare(root: Path, archive: Path | None = None, raw_dir: Path | None = None,
            output: Path | None = None, manifest_path: Path | None = None,
            split_method: str = "epitope_group") -> dict:
    root = root.resolve()
    archive = archive or root / "data/raw/asep-dataset.zip"
    raw_dir = raw_dir or root / "data/raw/asep_curated"
    output = output or root / "data/processed/asep.pt"
    manifest_path = manifest_path or root / "results/asep_data_manifest.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing processed cache: {output}")
    extracted = extract_dataset(archive, raw_dir)
    id_files = list(extracted.rglob("asepv1-AbDb-IDs.txt"))
    split_files = list(extracted.rglob("split_dict.pt"))
    graph_dirs = [p for p in extracted.rglob("asepv1_interim_graphs") if p.is_dir()]
    if len(id_files) != 1 or len(split_files) != 1 or len(graph_dirs) != 1:
        raise ValueError("Ambiguous or incomplete AsEP release layout")
    identifiers = id_files[0].read_text().splitlines()
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate complex identifiers")
    split_raw = torch.load(split_files[0], map_location="cpu", weights_only=False)[split_method]
    # The release uses 'val'; accept 'valid' only as a documented alias.
    validation_key = "val" if "val" in split_raw else "valid"
    split_indices = {name: torch.as_tensor(split_raw[source], dtype=torch.long)
                     for name, source in (("train", "train"), ("val", validation_key), ("test", "test"))}
    combined = torch.cat(list(split_indices.values()))
    if sorted(combined.tolist()) != list(range(len(identifiers))):
        raise ValueError("Official split is not an exhaustive disjoint partition")
    split = {name: [identifiers[index] for index in indices.tolist()]
             for name, indices in split_indices.items()}
    member_split = {identifier: name for name, values in split.items() for identifier in values}
    samples, rows = [], []
    for i, identifier in enumerate(identifiers):
        graph_file = graph_dirs[0] / f"{identifier}.pt"
        raw = torch.load(graph_file, map_location="cpu", weights_only=False)
        sample = convert_graph(raw, identifier)
        samples.append(sample)
        nb, ng = len(sample["x_b"]), len(sample["x_g"])
        rows.append({"id": identifier, "split": member_split[identifier],
                     "graph_sha256": sha256(graph_file), "antibody_cdr_nodes": nb,
                     "antigen_surface_nodes": ng, "antibody_edges": sample["edge_index_b"].shape[1],
                     "antigen_edges": sample["edge_index_g"].shape[1],
                     "positive_contacts": sample["labels"]["edge_index_bg"].shape[1],
                     "positive_antigen_nodes": int(sample["labels"]["y_g"].sum())})
        if (i + 1) % 200 == 0:
            print("processed graph pairs", i + 1, flush=True)
    summaries = {}
    for name in split:
        subset = [row for row in rows if row["split"] == name]
        summaries[name] = {"complexes": len(subset),
                           "antigen_nodes": sum(row["antigen_surface_nodes"] for row in subset),
                           "antibody_nodes": sum(row["antibody_cdr_nodes"] for row in subset),
                           "positive_antigen_nodes": sum(row["positive_antigen_nodes"] for row in subset),
                           "macro_prevalence": float(np.mean([row["positive_antigen_nodes"] / row["antigen_surface_nodes"] for row in subset]))}
    reference = root / "tmp/reference-asep"
    source = {"dataset_url": DATASET_URL, "code_url": SOURCE_URL,
              "archive_sha256": sha256(archive), "split_sha256": sha256(split_files[0]),
              "id_list_sha256": sha256(id_files[0]), "official_split_method": split_method,
              "official_validation_key": validation_key}
    if reference.exists():
        source["reference_commit"] = subprocess.check_output(
            ["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
        source["reference_converter_sha256"] = sha256(reference / "asep/data/asepv1_dataset.py")
    bundle = {"samples": samples, "split": split, "split_indices": split_indices, "source": source}
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output)
    manifest = {"source": source, "cache_sha256": sha256(output),
                "protocol": "Official AsEP 1.2.0 curated graphs; 4.5A contacts; CDR antibody nodes and nonburied antigen nodes",
                "schema": {"inputs": {"x_b": "float32[Nb,512] AntiBERTy/IgFold embedding",
                                      "x_g": "float32[Ng,480] ESM2-35M embedding",
                                      "onehot_b": "float32[Nb,20]", "onehot_g": "float32[Ng,20]",
                                      "edge_index_b": "int64[2,Eb] within antibody",
                                      "edge_index_g": "int64[2,Eg] within antigen"},
                           "labels": {"y_b": "float32[Nb]", "y_g": "float32[Ng]",
                                      "edge_index_bg": "int64[2,Ebg] true contacts, row0 antibody/row1 antigen; supervision only"}},
                "counts": summaries, "split": split, "complexes": rows,
                "label_policy": "Test labels used only for archive/schema counts; no model/hyperparameter selection."}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(summaries, indent=2), flush=True)
    print("saved", output, flush=True)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split-method", choices=["epitope_group", "epitope_ratio"], default="epitope_group")
    args = parser.parse_args()
    torch.set_num_threads(2)
    prepare(Path(__file__).resolve().parents[2], args.archive, args.raw_dir,
            args.output, args.manifest, args.split_method)
