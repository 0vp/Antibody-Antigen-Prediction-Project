"""Extract original AsEP PLM features from label-free JSON sequence/mask jobs."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from .frozen_embeddings import AsepFrozenEmbedder


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_mask(indices, length: int, name: str) -> torch.Tensor:
    if not isinstance(indices, list) or any(type(i) is not int for i in indices):
        raise ValueError(f"{name} must be a list of integer full-sequence indices")
    if indices != sorted(set(indices)) or not indices or indices[0] < 0 or indices[-1] >= length:
        raise ValueError(f"{name} must be nonempty, unique, ascending and within the full sequence")
    result = torch.zeros(length, dtype=torch.bool)
    result[indices] = True
    return result


def run(jobs_path: Path, output: Path, manifest_path: Path, full_sequence: bool = False) -> dict:
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to replace an existing feature cache or manifest")
    jobs_payload = json.loads(jobs_path.read_text(encoding="utf8"))
    jobs = jobs_payload["jobs"]
    ids = [job["id"] for job in jobs]
    if not jobs or len(ids) != len(set(ids)):
        raise ValueError("A nonempty unique-ID extraction job list is required")
    torch.set_num_threads(2)
    embedder = AsepFrozenEmbedder(device="cpu")
    features, rows, failed = {}, [], []
    started = time.perf_counter()
    for index, job in enumerate(jobs, 1):
        ident = job["id"]
        try:
            h, l, ag = job["heavy_sequence"], job["light_sequence"], job["antigen_sequence"]
            masks, indices = {}, {}
            for field, length, sequence, name in (("antibody_cdr_indices", len(h)+len(l), h+l, "ab_node_sequence"),
                                                   ("antigen_surface_indices", len(ag), ag, "ag_node_sequence")):
                if field not in job and full_sequence:
                    continue
                masks[field] = index_mask(job[field], length, field)
                indices[field] = job[field]
                if name in job and job[name] != "".join(sequence[i] for i in job[field]):
                    raise ValueError(f"{name} disagrees with full-sequence mask order")
            sample_started = time.perf_counter()
            features[ident] = (embedder.full_features(h, l, ag) if full_sequence else
                               embedder.masked_features(h, l, ag, masks["antibody_cdr_indices"], masks["antigen_surface_indices"]))
            rows.append({"id": ident, "full_lengths": {"H": len(h), "L": len(l), "ag": len(ag)},
                         "node_counts": {key: len(value) for key, value in features[ident].items()},
                         "sequence_sha256": {key: hashlib.sha256(value.encode()).hexdigest() for key, value in (("H", h), ("L", l), ("ag", ag))},
                         "indices_sha256": {key: hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest() for key, value in indices.items()},
                         "seconds": time.perf_counter()-sample_started})
        except Exception as error:
            # Fail closed on inconsistent or unsupported construct/mask inputs.
            # Do not silently truncate, change chains, impute or alter the cohort.
            failed.append({"id": ident, "reason": str(error)})
        if index % 10 == 0 or index == len(jobs):
            print("extracted", index, "/", len(jobs), "successful", len(features), "failed", len(failed), flush=True)
    provenance = {"protocol": "Original-model frozen sequence features from full experimental constructs; masks applied after sequence inference. No coordinates, binding labels, contacts or task predictions accessed.",
                  "input_jobs_path": str(jobs_path.resolve()), "input_jobs_sha256": digest(jobs_path),
                  "input_source": jobs_payload.get("source", {}), "model_provenance": embedder.provenance(),
                  "extractor_sha256": digest(Path(__file__)), "embedding_module_sha256": digest(Path(__file__).with_name("frozen_embeddings.py")),
                  "full_sequence_output": full_sequence, "torch_threads": 2, "seconds": time.perf_counter()-started,
                  "requested": len(jobs), "successful": len(features), "failed": failed, "complexes": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix+".tmp")
    torch.save({"features": features, "source": provenance}, temporary)
    temporary.replace(output)
    provenance["cache_sha256"] = digest(output)
    manifest_path.write_text(json.dumps(provenance, indent=2), encoding="utf8")
    print("feature cache", output, "manifest", manifest_path, flush=True)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--full-sequence", action="store_true", help="Store full arrays; geometry masks may be applied later")
    args = parser.parse_args()
    run(args.jobs, args.output, args.manifest, args.full_sequence)


if __name__ == "__main__":
    main()
