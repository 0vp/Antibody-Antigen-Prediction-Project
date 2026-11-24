"""Sample only the Slurm-allocated GPU; append telemetry without touching checkpoints."""

import argparse
import csv
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

FIELDS = (
    "uuid",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "power.draw",
    "temperature.gpu",
)
KEYS = (
    "gpu_utilization_percent",
    "memory_activity_percent",
    "memory_used_mib",
    "memory_total_mib",
    "power_watts",
    "temperature_c",
)


def parse_sample(output):
    records = list(csv.reader(output.strip().splitlines(), skipinitialspace=True))
    if len(records) != 1 or len(records[0]) != len(FIELDS):
        raise ValueError("Expected exactly one allocated GPU")
    values = {"gpu_uuid": records[0][0]}
    for key, raw in zip(KEYS, records[0][1:], strict=True):
        try:
            values[key] = float(raw)
        except ValueError:
            values[key] = None
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gpu", help="Allocated GPU UUID; auto-detects a single visible GPU")
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("A positive sampling interval is required")
    if not args.gpu:
        visible = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True, timeout=10
            )
            .strip()
            .splitlines()
        )
        if len(visible) != 1:
            parser.error("Multiple GPUs are visible; provide the allocated GPU UUID with --gpu")
        args.gpu = visible[0].strip()
    command = [
        "nvidia-smi",
        "--id=" + args.gpu,
        "--query-gpu=" + ",".join(FIELDS),
        "--format=csv,noheader,nounits",
    ]
    while not args.run.is_dir():
        time.sleep(1)
    while True:
        try:
            output = subprocess.check_output(command, text=True, timeout=10)
            row = parse_sample(output)
        except (subprocess.SubprocessError, ValueError, OSError) as error:
            row = {"telemetry_error": str(error)}
        row["timestamp"] = datetime.now(UTC).isoformat()
        with (args.run / "gpu.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
