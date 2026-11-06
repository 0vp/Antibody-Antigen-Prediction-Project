"""Run a bounded MMseqs-GPU search and record exact inputs, binary and commands.

Standalone standard-library entry point for ``uv run --no-project --python 3.12``
on a CUDA host. The caller installs the pinned MMseqs2 GPU release; no credentials
or dataset labels are needed on the worker.
"""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmseqs", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", default="supervised")
    parser.add_argument("--cov-modes", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--min-seq-id", type=float, default=0.4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-seconds", type=int, default=1200)
    parser.add_argument("--instance", default="qasim-l4")
    parser.add_argument("--zone", default="us-east1-b")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    targets = sum(line.startswith(">") for line in args.target.open())
    if not targets:
        raise ValueError("Empty target FASTA")
    started = time.monotonic()
    commands = []

    def run(arguments):
        remaining = args.max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Bounded GPU search time exhausted")
        command = [str(args.mmseqs), *map(str, arguments)]
        print(json.dumps({"command": command}), flush=True)
        subprocess.run(command, check=True, timeout=remaining)
        commands.append(command)

    target_db = args.output / f"{args.prefix}-target"
    padded = args.output / f"{args.prefix}-target-gpu"
    run(["createdb", args.target, target_db, "-v", 1])
    run(["makepaddedseqdb", target_db, padded, "-v", 1])
    alignments = {}
    for mode in args.cov_modes:
        result = args.output / f"{args.prefix}-cov{mode}.tsv"
        run(
            [
                "easy-search",
                args.query,
                padded,
                result,
                args.output / f"{args.prefix}-tmp-{mode}",
                "--gpu",
                1,
                "--min-seq-id",
                args.min_seq_id,
                "-c",
                0.8,
                "--cov-mode",
                mode,
                "--max-seqs",
                targets,
                "--min-aln-len",
                20,
                "--max-accept",
                1,
                "--alignment-mode",
                3,
                "--threads",
                args.threads,
                "-e",
                0.001,
                "--format-output",
                "query,target,fident,alnlen,qcov,tcov,evalue",
                "-v",
                1,
            ]
        )
        alignments[result.name] = digest(result)
    provenance = {
        "backend": "mmseqs-gpu",
        "complete": True,
        "mmseqs_version": subprocess.check_output([str(args.mmseqs), "version"], text=True).strip(),
        "binary_sha256": digest(args.mmseqs),
        "binary_release": "https://github.com/soedinglab/MMseqs2/releases/tag/18-8cc5c",
        "fasta_sha256": {
            args.query.name: digest(args.query),
            args.target.name: digest(args.target),
        },
        "alignment_sha256": alignments,
        "commands": commands,
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "instance": args.instance,
        "zone": args.zone,
        "elapsed_seconds": time.monotonic() - started,
        "prefilter": (
            "GPU maximum-sensitivity ungapped prefilter; no reduced-sensitivity k-mer setting"
        ),
        "thresholds": {
            "identity": args.min_seq_id,
            "coverage": 0.8,
            "coverage_modes": args.cov_modes,
            "evalue": 0.001,
            "minimum_alignment_length": 20,
        },
    }
    (args.output / f"{args.prefix}-provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(
        json.dumps({"complete": True, "elapsed_seconds": provenance["elapsed_seconds"]}), flush=True
    )


if __name__ == "__main__":
    main()
