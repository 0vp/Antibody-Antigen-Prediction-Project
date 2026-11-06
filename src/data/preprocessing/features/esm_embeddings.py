"""Cache exact-sequence ESM-2 representations with full coverage and explicit windowing.

Run on a CUDA host with torch, transformers and huggingface_hub installed. Model
inputs are sequences only; no binding labels or split membership enter the encoder.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def main():
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--revision")
    parser.add_argument("--max-seconds", type=int, default=24000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Keep a resumed cache tied to its original immutable checkpoint.
    previous_path = args.output / "model.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else None
    revision = args.revision or (
        previous["revision"] if previous else HfApi().model_info(args.model).sha
    )
    if previous and (previous["model"] != args.model or previous["revision"] != revision):
        raise ValueError("Model or checkpoint differs from existing cache")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = (
        AutoModel.from_pretrained(args.model, revision=revision, add_pooling_layer=False)
        .eval()
        .cuda()
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    provenance = {
        "model": args.model,
        "revision": revision,
        "layer": "last_hidden_state",
        "output_dtype": "float32",
        "compute_dtype": "float32",
        "window_size": 1022,
        "stride": 894,
        "aggregation": "overlap weighted by min(distance_to_window_edge,64)",
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "sequence_source_sha256": hashlib.sha256(args.sequences.read_bytes()).hexdigest(),
    }
    if previous:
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
            "sequence_source_sha256",
        ):
            if previous.get(key) != provenance[key]:
                raise ValueError(f"Embedding cache fingerprint changed: {key}")
        provenance["gpu_history"] = sorted(
            set(previous.get("gpu_history", [previous["gpu"]])) | {provenance["gpu"]}
        )
    (args.output / "model.json").write_text(json.dumps(provenance, indent=2) + "\n")
    rows = [json.loads(line) for line in args.sequences.open()]
    rows.sort(key=lambda row: (row["length"], row["sequence_id"]))
    start_time = time.monotonic()
    for index, row in enumerate(rows, 1):
        if time.monotonic() - start_time > args.max_seconds:
            raise SystemExit("Time limit reached; outputs are resumable")
        sequence = row["sequence"]
        key = row["sequence_id"]
        dest = args.output / key[:2] / f"{key}.npz"
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as cached:
                if (
                    cached["sequence"].item() != sequence
                    or cached["embedding"].shape != (len(sequence), model.config.hidden_size)
                    or cached["embedding"].dtype != np.float32
                ):
                    raise ValueError("Cached embedding does not match sequence or schema")
            continue
        if hashlib.sha256(sequence.encode()).hexdigest() != key:
            raise ValueError("Sequence hash mismatch")
        accum = np.zeros((len(sequence), model.config.hidden_size), dtype=np.float32)
        coverage = np.zeros(len(sequence), dtype=np.float32)
        for begin in range(0, len(sequence), 894):
            end = min(begin + 1022, len(sequence))
            chunk = sequence[begin:end]
            inputs = tokenizer(chunk, return_tensors="pt", add_special_tokens=True)
            inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.inference_mode():
                hidden = (
                    model(**inputs).last_hidden_state[0, 1 : len(chunk) + 1].float().cpu().numpy()
                )
            if hidden.shape[0] != len(chunk):
                raise ValueError("Tokenizer changed residue count")
            weights = np.minimum(
                np.minimum(np.arange(len(chunk)) + 1, len(chunk) - np.arange(len(chunk))), 64
            ).astype(np.float32)
            accum[begin:end] += hidden * weights[:, None]
            coverage[begin:end] += weights
            if end == len(sequence):
                break
        accum /= coverage[:, None]
        if not np.isfinite(accum).all() or np.any(coverage <= 0):
            raise ValueError("Invalid embedding")
        temporary = dest.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                embedding=accum,
                sequence=np.array(sequence),
                sequence_id=np.array(key),
                window_weight=coverage,
            )
        temporary.replace(dest)
        print(
            json.dumps(
                {
                    "index": index,
                    "total": len(rows),
                    "sequence_id": key,
                    "length": len(sequence),
                    "elapsed_seconds": round(time.monotonic() - start_time, 1),
                }
            ),
            flush=True,
        )
    (args.output / "complete.json").write_text(
        json.dumps({"sequences": len(rows), "status": "complete", "model_revision": revision})
        + "\n"
    )


if __name__ == "__main__":
    main()
