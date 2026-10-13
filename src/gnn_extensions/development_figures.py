"""Scientific plots of saved exploratory development evidence; no inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def draw_family(ax, summary, title, names):
    variants = list(summary["mean_ap"])
    values = [summary["mean_ap"][variant] for variant in variants]
    colors = ["#536879" if variant in ("baseline", "none") else "#c0ccd4" for variant in variants]
    colors[-1] = "#167d8d"
    positions = np.arange(len(variants))
    ax.barh(positions, values, color=colors, height=.55)
    for index, variant in enumerate(variants):
        seeds = summary["per_seed_ap"][variant]
        ax.scatter(list(seeds.values()), [index]*len(seeds), c="#172d3c", s=23, zorder=4)
        ax.text(values[index]+.012, index-.16, f"{values[index]:.4f}", fontsize=10)
    ax.set_yticks(positions, [names.get(variant, variant) for variant in variants])
    ax.invert_yaxis()
    ax.set_xlim(0, .65)
    ax.set_xlabel("Macro average precision (AP)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x", color="#e3e7e9", zorder=0)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpnn", type=Path, default=ROOT/"results/external_development_mpnn_24epoch_3seed_summary.json")
    parser.add_argument("--pst", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new path to preserve earlier figures")
    mpnn = json.loads(args.mpnn.read_text())
    pst = json.loads(args.pst.read_text()) if args.pst else None
    for summary in [mpnn]+([pst] if pst else []):
        if summary["external_confirmation_evaluated"] or summary["development_complexes"] != 41:
            raise ValueError("Expected exploratory41-complex development evidence")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3 if pst else 2, figsize=(16 if pst else 12, 5.3),
                                gridspec_kw={"width_ratios": [1.25, 1.25, 1.55] if pst else [1.1, 1.5]})
    draw_family(axes[0], mpnn, "A  Full-backbone GNN transfer (24 epochs)",
                dict(baseline="Surface baseline", capacity="Extra sequence capacity",
                     random="Frozen random GNN", pretrained="Frozen pretrained GNN"))
    effects = [("MPNN − baseline", mpnn["paired_comparisons"]["pretrained_minus_baseline"]),
               ("MPNN − capacity", mpnn["paired_comparisons"]["pretrained_minus_capacity"]),
               ("MPNN − random GNN", mpnn["paired_comparisons"]["pretrained_minus_random"])]
    if pst:
        draw_family(axes[1], pst, f"B  Graph-conditioned PLM ({pst.get('training_budget_epochs', 24)} epochs)",
                    dict(none="Sequence branch only", empty="Unary structural control", graph="Full antigen graph"))
        effects += [("PST graph − sequence", pst["paired_comparisons"]["graph_minus_none"]),
                    ("PST graph − unary", pst["paired_comparisons"]["graph_minus_empty"])]
    ax = axes[-1]
    for index, (label, effect) in enumerate(effects):
        low, high = effect["ci95"]
        delta = effect["delta"]
        ax.plot([low, high], [index, index], color="#167d8d", linewidth=2)
        ax.scatter([delta], [index], color="#172d3c", s=34, zorder=4)
    ax.axvline(0, color="#536879", linewidth=1)
    ax.axvline(.02, color="#c17f28", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(effects)), [label for label, _ in effects])
    ax.invert_yaxis()
    ax.set_xlabel("Paired AP change; 95% antigen-cluster interval")
    ax.set_title(f"{'C' if pst else 'B'}  Gains and uncertainty", loc="left", fontweight="bold")
    ax.grid(axis="x", color="#e3e7e9")
    figure.suptitle("Exploratory development evidence — confirmation scores remain unopened", fontsize=14, x=.03, ha="left")
    figure.text(.03, .025,
                "41 complexes /30 exact-antigen clusters; three seeds. Dots on bars are individual seeds; orange dash is the +0.02 AP reference.\n"
                "Intervals average seeds before cluster bootstrap; no adaptive-search correction.", fontsize=9)
    figure.tight_layout(rect=(0, .07, 1, .94), w_pad=2.5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=190, bbox_inches="tight")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
