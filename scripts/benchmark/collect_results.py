"""Gather every finished supervised arm into one table.

Each arm writes ``test.json`` into its own run directory, named ``<arm>-s<seed>``. This
walks the run roots it is given, groups by arm, and reports the mean across seeds with
the spread, so a difference between arms can be read against the noise that one training
seed contributes.

Macro AP (``epitope_auprc_per_example``) is the headline because it weights complexes
equally; pooled AP is reported beside it because the two can disagree when complexes
differ in size.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = (
    ("macro_ap", "epitope_auprc_per_example"),
    ("pooled_ap", "epitope_auprc"),
    ("f1", "epitope_f1"),
    ("mcc", "epitope_mcc"),
    ("contact_ap", "contact_auprc_per_example"),
)


def arm_and_seed(name: str) -> tuple[str, str]:
    """Split ``attn-nocode-frozen-s230224`` into its arm and its seed."""
    if "-s" in name:
        arm, _, seed = name.rpartition("-s")
        if seed.isdigit():
            return arm, seed
    return name, "-"


def collect(roots: list[Path]) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = defaultdict(list)
    for root in roots:
        if not root.is_dir():
            continue
        for directory in sorted(root.iterdir()):
            result = directory / "test.json"
            if not result.is_file():
                continue
            try:
                scores = json.loads(result.read_text())
            except json.JSONDecodeError:
                print(f"  ! unreadable {result}")
                continue
            arm, seed = arm_and_seed(directory.name)
            runs[f"{root.name}/{arm}"].append({"seed": seed, "scores": scores})
    return runs


def summarise(values: list[float]) -> str:
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    spread = statistics.stdev(values)
    return f"{statistics.mean(values):.4f} ± {spread:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+", help="run roots to scan")
    parser.add_argument("--out", type=Path, help="write the table here as well")
    args = parser.parse_args()

    runs = collect(args.roots)
    if not runs:
        print("no finished arms found yet")
        return

    header = ["arm", "seeds"] + [name for name, _ in METRICS]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    order = sorted(
        runs,
        key=lambda arm: (
            -statistics.mean(
                [r["scores"].get("epitope_auprc_per_example", math.nan) for r in runs[arm]]
            )
        ),
    )
    for arm in order:
        entries = runs[arm]
        row = [arm, str(len(entries))]
        for _, key in METRICS:
            row.append(summarise([e["scores"][key] for e in entries if key in e["scores"]]))
        lines.append("| " + " | ".join(row) + " |")

    table = "\n".join(lines)
    print(table)
    print()
    for arm in order:
        seeds = ", ".join(sorted(e["seed"] for e in runs[arm]))
        examples = {int(e["scores"].get("epitope_examples", 0)) for e in runs[arm]}
        print(f"{arm}: seeds {seeds}, test complexes {sorted(examples)}")
    if args.out:
        args.out.write_text(table + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
