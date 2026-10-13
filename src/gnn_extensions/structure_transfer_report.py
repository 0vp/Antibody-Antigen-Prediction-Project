"""Render frozen confirmation evidence from saved predictions, without inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .confirmation_analysis import analyze

ROOT = Path(__file__).resolve().parents[2]
NAMES = {
    "mpnn_baseline": "Surface baseline",
    "mpnn_capacity": "Extra sequence capacity",
    "mpnn_random": "Frozen random ProteinMPNN",
    "mpnn_pretrained": "Pretrained ProteinMPNN adapter",
    "pst_none": "PST sequence branch only",
    "pst_empty": "PST unary structural control",
    "pst_graph": "PST with antigen contact graph",
}
CONTRASTS = [
    ("mpnn_pretrained_minus_mpnn_baseline", "MPNN − baseline"),
    ("mpnn_pretrained_minus_mpnn_capacity", "MPNN − extra capacity"),
    ("mpnn_pretrained_minus_mpnn_random", "MPNN − random GNN"),
    ("pst_graph_minus_mpnn_baseline", "PST graph − baseline"),
    ("pst_graph_minus_pst_none", "PST graph − sequence"),
    ("pst_graph_minus_pst_empty", "PST graph − unary"),
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 6.2),
                                gridspec_kw={"width_ratios": [1.1, 1.25]})
    names = list(NAMES)
    positions = np.arange(len(names))
    means = [summary["variants"][name]["summary"]["ap"]["mean"] for name in names]
    colors = ["#526878", "#b8c4cb", "#b8c4cb", "#147d8d", "#b8c4cb", "#b8c4cb", "#8b529e"]
    ax = axes[0]
    ax.barh(positions, means, color=colors, height=.57)
    for index, name in enumerate(names):
        values = [value["ap"] for value in summary["variants"][name]["per_seed"].values()]
        ax.scatter(values, [index]*len(values), c="#182e3d", s=22, zorder=3)
        ax.text(max(values)+.008, index+.08, f"{means[index]:.4f}", fontsize=10)
    ax.set_yticks(positions, [NAMES[name] for name in names])
    ax.invert_yaxis()
    ax.set_xlim(0, .48)
    ax.set_xlabel("Macro average precision (0–1)")
    ax.set_title("A  Held-out AP; dots show three training seeds", loc="left", fontweight="bold", fontsize=11)
    ax.grid(axis="x", color="#e0e6e8")
    ax.set_axisbelow(True)
    ax = axes[1]
    for index, (key, _) in enumerate(CONTRASTS):
        effect = summary["contrasts"][key]
        color = "#147d8d" if index < 3 else "#8b529e"
        ax.plot(np.asarray(effect["ci_family"])*100, [index]*2, color=color, alpha=.5, linewidth=1.4)
        ax.plot(np.asarray(effect["ci95"])*100, [index]*2, color=color, linewidth=5, solid_capstyle="butt")
        ax.scatter([effect["delta"]*100], [index], c="#182e3d", s=32, zorder=4)
    ax.axvline(0, color="#526878", linewidth=1)
    ax.axvline(2, color="#bd7e25", linestyle="--", linewidth=1.3)
    ax.set_yticks(range(len(CONTRASTS)), [label for _, label in CONTRASTS])
    ax.set_ylim(len(CONTRASTS)-.5, -.6)
    ax.set_xlim(-2, 11)
    ax.set_xlabel("Paired change in AP points (100 × Δ AP)")
    ax.set_title("B  Gains and antigen-cluster uncertainty", loc="left", fontweight="bold", fontsize=11)
    ax.grid(axis="x", color="#e0e6e8")
    figure.legend(handles=[Line2D([0], [0], color="#526878", lw=5, label="Ordinary 95% interval"),
                       Line2D([0], [0], color="#526878", lw=1.4, alpha=.5, label="Six-comparison adjusted interval"),
                       Line2D([0], [0], color="#bd7e25", lw=1.3, ls="--", label="+2 AP-point practical reference")],
              loc="lower center", bbox_to_anchor=(.57, .095), ncol=3, frameon=False, fontsize=9)
    figure.suptitle("Frozen external confirmation: two observed gains, adjusted uncertainty remains", x=.025,
                   ha="left", fontsize=14, fontweight="bold")
    figure.text(.025, .025,
        "102 new complexes / 69 exact-antigen clusters; three seeds; 24-epoch budgets. All seven conditions and six comparisons frozen before scoring.\n"
        "Cluster intervals average seeds before resampling; they exclude training/search uncertainty. Component pipeline; not full SurfBind reproduction.",
        fontsize=9, color="#374955")
    figure.tight_layout(rect=(0, .17, 1, .93), w_pad=2.6)
    figure.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT/"results/structure_transfer_frozen_protocol.json")
    parser.add_argument("--predictions", type=Path, default=ROOT/"results/structure_transfer_confirmation_predictions.json")
    parser.add_argument("--receipt", type=Path, default=ROOT/"results/structure_transfer_confirmation_attempt.json")
    parser.add_argument("--junit", type=Path, default=ROOT/"results/smoke_tests_structure_transfer_frozen.xml")
    parser.add_argument("--prefix", type=Path, default=ROOT/"results/structure_transfer_confirmation_report")
    args = parser.parse_args()
    outputs = {extension: args.prefix.with_suffix(extension) for extension in (".json", ".csv", ".png")}
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("Choose a new output prefix to preserve saved evidence")
    protocol = json.loads(args.protocol.read_text())
    predictions = json.loads(args.predictions.read_text())
    receipt = json.loads(args.receipt.read_text())
    if (receipt["status"] != "complete" or receipt["protocol_sha256"] != sha256(args.protocol)
            or receipt["prediction_sha256"] != sha256(args.predictions)):
        raise ValueError("Receipt does not bind the completed protocol and predictions")
    split = json.loads(Path(protocol["split"]["path"]).read_text())
    summary = analyze(protocol, predictions, split, sha256(args.protocol))
    suites = list(ET.parse(args.junit).getroot().iter("testsuite"))
    checks = {key: sum(int(suite.attrib.get(key, 0)) for suite in suites)
              for key in ("tests", "errors", "failures", "skipped")}
    baseline = summary["variants"]["mpnn_baseline"]["summary"]["ap"]["mean"]
    evidence = dict(confirmation=summary,
        smoke_checks=checks,
        main_candidates={name: dict(
            relative_ap_gain=summary["contrasts"][name+"_minus_mpnn_baseline"]["delta"]/baseline,
            observed_gain_meets_practical_reference=summary["contrasts"][name+"_minus_mpnn_baseline"]["point_delta_at_least_practical_reference"],
            family_corrected_superiority_established=summary["contrasts"][name+"_minus_mpnn_baseline"]["family_interval_above_zero"])
            for name in ("mpnn_pretrained", "pst_graph")},
        interpretation="Both candidates have observed +2.9 AP-point gains over baseline, positive in all three seeds. "
                       "Ordinary 95% intervals exclude zero; predeclared six-comparison intervals include zero. "
                       "MPNN gains over capacity/random controls remain uncertain; PST empty-edge control is outside pretraining distribution.",
        inputs={str(path): sha256(path) for path in (args.protocol, args.predictions, args.receipt, args.junit)})
    args.prefix.parent.mkdir(parents=True, exist_ok=True)
    with outputs[".csv"].open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["variant", "trainable_parameters", "ap", "ap_seed_sd", "auc", "f1", "mcc"])
        writer.writeheader()
        for name, value in summary["variants"].items():
            writer.writerow(dict(variant=name, trainable_parameters=value["params"],
                ap=value["summary"]["ap"]["mean"], ap_seed_sd=value["summary"]["ap"]["seed_sd"],
                **{metric: value["summary"][metric]["mean"] for metric in ("auc", "f1", "mcc")}))
    render(summary, outputs[".png"])
    with outputs[".json"].open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2)
    print(json.dumps(dict(outputs={key: str(value) for key, value in outputs.items()}, smoke=checks), indent=2))


if __name__ == "__main__":
    main()
