"""Render matched-cohort performance and paired ablations as Markdown and LaTeX."""

import argparse
import json
from pathlib import Path

ARMS = {
    "atomic-no-code-100k": "Atomic, 100k, code losses disabled",
    "atomic-100k": "Atomic, 100k, original objective",
    "atomic-random": "Atomic, random initialization",
    "surface-pretrained": "Surface, pretrained attention",
    "surface": "Surface, random initialization",
    "atomic-10k": "Atomic, 10k, original objective",
    "esm-only": "ESM only",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    old = json.loads(args.baseline.read_text())
    scores = old["test_metrics"]
    paired = {}
    if args.run:
        scores["atomic-no-code-100k"] = json.loads((args.run / "test.json").read_text())
        audit = json.loads((args.run / "paired.json").read_text())
        assert audit["complexes"] == 48 and audit["groups"] == 26
        paired = audit["no_code_ablation"]
    tables = []
    rows = []
    for key, label in ARMS.items():
        values = ["Pending"] * 4
        if key in scores:
            score = scores[key]
            assert score["epitope_examples"] == 48 and score["epitope_residues"] == 8134
            values = [
                f"{score['epitope_' + metric]:.4f}"
                for metric in ("auprc_per_example", "auprc", "f1", "mcc")
            ]
        rows.append([label, *values])
    tables.append(
        (
            "Held-out epitope prediction on 48 human-protein complexes",
            ["Model", "Macro AP", "Pooled AP", "F1", "MCC"],
            rows,
        )
    )
    rows = []
    for key in ("atomic-100k", "atomic-random", "surface-pretrained"):
        values = ["Pending", "Pending"]
        if key in paired:
            d = paired[key]
            values = [f"{d['delta']:+.4f}", f"[{d['low']:+.4f}, {d['high']:+.4f}]"]
        rows.append([ARMS[key], *values])
    tables.append(
        (
            "Paired macro AP difference (100k without code losses minus comparator)",
            ["Comparator", "Difference", "95% interval"],
            rows,
        )
    )
    md, tex = [], []
    for title, header, rows in tables:
        md.extend([f"## {title}", "", " | ".join(header), " | ".join(["---"] * len(header))])
        md.extend(" | ".join(row) for row in rows)
        md.append("")
        tex.extend(
            [
                r"\begin{table}[htbp]",
                r"\centering",
                r"\caption{" + title + "}",
                r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
                r"\hline",
            ]
        )
        for row in [header, *rows]:
            tex.append(" & ".join(c.replace("%", r"\%") for c in row) + r" \\")
            if row == header:
                tex.append(r"\hline")
        tex.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    note = (
        "Macro AP weights complexes equally. F1 and MCC use validation-selected thresholds. "
        "Intervals resample 26 antigen groups 5,000 times and condition on one training seed. "
        "The surface comparators use an adapted point featurizer and residue head."
    )
    md.append(note)
    if not args.run:
        md.append("\nPending cells require the new full checkpoint and supervised evaluation.")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "performance-ablation.md").write_text("\n".join(md) + "\n")
    (args.out / "performance-ablation.tex").write_text("\n".join(tex) + "\n% " + note + "\n")


if __name__ == "__main__":
    main()
