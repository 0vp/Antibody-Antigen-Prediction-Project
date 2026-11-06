"""Validate the completed ESM cache and export independently downloadable shards."""

import argparse
import hashlib
import io
import json
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.packaging.shards import Shards
from data.paths import data_root


def validated_cache(archive_path, sequences, seen, reference):
    """Stream one immutable cache, checking every sequence and its model fingerprint."""
    expected = archive_path.with_suffix(".tar.sha256").read_text().split()[0]
    with archive_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Transferred ESM archive checksum mismatch: {archive_path.name}")
    with tarfile.open(archive_path) as source:
        metadata = {}
        for member in source:
            if member.isfile() and member.name.endswith(("/model.json", "/complete.json")):
                metadata[member.name.rsplit("/", 1)[1]] = json.load(source.extractfile(member))
    model = metadata.get("model.json")
    complete = metadata.get("complete.json")
    if model is None or complete is None or complete.get("status") != "complete":
        raise ValueError(f"Incomplete embedding cache: {archive_path.name}")
    if (
        model["model"] != "facebook/esm2_t33_650M_UR50D"
        or complete["model_revision"] != model["revision"]
    ):
        raise ValueError("Unexpected embedding checkpoint")
    if reference:
        for key in (
            "model",
            "revision",
            "layer",
            "output_dtype",
            "compute_dtype",
            "window_size",
            "stride",
            "aggregation",
            "torch",
        ):
            if model.get(key) != reference[0].get(key):
                raise ValueError(f"Supplement cache fingerprint differs: {key}")
    else:
        reference.append(model)
    count = 0
    with tarfile.open(archive_path) as source:
        for member in source:
            if not member.isfile() or not member.name.endswith(".npz"):
                continue
            payload = source.extractfile(member).read()
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                key = data["sequence_id"].item()
                sequence = data["sequence"].item()
                values = data["embedding"]
                if key in seen or hashlib.sha256(sequence.encode()).hexdigest() != key:
                    raise ValueError("Duplicate or invalid sequence hash")
                if key not in sequences or sequence != sequences[key]["sequence"]:
                    raise ValueError("Sequence mismatch")
                if (
                    values.shape != (len(sequence), 1280)
                    or values.dtype != np.float32
                    or not np.isfinite(values).all()
                ):
                    raise ValueError("Embedding schema or finite-value failure")
                if data["window_weight"].shape != (len(sequence),) or np.any(
                    data["window_weight"] <= 0
                ):
                    raise ValueError("Uncovered residues")
            seen.add(key)
            count += 1
            yield key, sequence, payload, None
    if count != complete["sequences"]:
        raise ValueError("Cache completion count differs from its contents")
    yield (
        None,
        None,
        None,
        {
            "archive": archive_path.name,
            "archive_sha256": expected,
            "sequences": count,
            "sequence_source_sha256": model["sequence_source_sha256"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--release-id", default="v0.1.0-draft")
    args = parser.parse_args()
    root = data_root(args.data_root)
    release = root / "releases" / args.release_id
    directory = release / "shared/embeddings"
    archives = [directory / "esm2-650m.tar"] + sorted(directory.glob("esm2-650m-supplement-*.tar"))
    sequences = {
        r["sequence_id"]: r for r in map(json.loads, (directory / "sequences.jsonl").open())
    }
    writer = Shards(release, "shared/embeddings/esm2-650m", "all")
    records = []
    seen = set()
    reference = []
    sources = []
    for archive in archives:
        for key, sequence, payload, source_info in validated_cache(
            archive, sequences, seen, reference
        ):
            if source_info is not None:
                sources.append(source_info)
                continue
            records.append(
                {
                    "sequence_id": key,
                    "length": len(sequence),
                    "model": "facebook/esm2_t33_650M_UR50D",
                    "dimension": 1280,
                    "artifact": writer.add(f"{key}.npz", payload),
                }
            )
            if len(records) % 500 == 0:
                print(len(records), "validated embeddings", flush=True)
    writer.close()
    if seen != set(sequences):
        raise ValueError("Incomplete embedding cache")
    model = dict(reference[0])
    model["cache_sources"] = sources
    model["sequence_catalog_sha256"] = hashlib.sha256(
        (directory / "sequences.jsonl").read_bytes()
    ).hexdigest()
    target = release / "shared/embeddings/esm2-650m"
    (target / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    with (directory / "index.jsonl").open("w") as output:
        for record in records:
            output.write(json.dumps(record) + "\n")
    pq.write_table(pa.Table.from_pylist(records), directory / "index.parquet", compression="zstd")
    (release / "manifests/embedding-shards.json").write_text(
        json.dumps(writer.inventory, indent=2) + "\n"
    )
    (release / "reports/embedding-validation.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "sequences": len(records),
                "dimension": 1280,
                "dtype": "float32",
                "all_residues_covered": True,
                "cache_sources": sources,
            },
            indent=2,
        )
        + "\n"
    )
    print("Embedding export complete", flush=True)


if __name__ == "__main__":
    main()
