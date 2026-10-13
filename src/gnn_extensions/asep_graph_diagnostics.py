"""Training-only antigen neighborhood diagnostics; no model predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(samples):
    """Summarize only the caller-supplied training graphs, using input edges.

    Directed edge columns count as messages exactly as in mean GraphSAGE.
    Self edges and duplicate edge columns are retained if present in the cache.
    Neighbor class fractions exclude isolated targets, whose separate counts
    make the undefined-neighborhood case explicit.
    """
    rows = []
    pooled_positive_fractions, pooled_negative_fractions = [], []
    total = dict(complexes=0, antigen_nodes=0, positive_nodes=0, negative_nodes=0,
                 directed_edge_columns=0, self_edge_columns=0, duplicate_edge_columns=0,
                 isolated_nodes=0, isolated_positive_nodes=0, positive_targets_with_neighbors=0,
                 positive_targets_majority_negative=0)
    edge_classes = {name: 0 for name in ("negative_to_negative", "negative_to_positive",
                                        "positive_to_negative", "positive_to_positive")}
    for sample in samples:
        labels = sample["labels"]["y_g"].bool()
        source, target = sample["edge_index_g"]
        degree = torch.bincount(target, minlength=len(labels))
        positive_incoming = torch.bincount(target, weights=labels[source].double(), minlength=len(labels))
        fraction = positive_incoming / degree.clamp_min(1)
        positive = labels & (degree > 0)
        negative = ~labels & (degree > 0)
        pos_values, neg_values = fraction[positive], fraction[negative]
        pooled_positive_fractions.extend(pos_values.tolist())
        pooled_negative_fractions.extend(neg_values.tolist())
        majority_negative = int((pos_values < .5).sum())
        total["complexes"] += 1
        total["antigen_nodes"] += len(labels)
        total["positive_nodes"] += int(labels.sum())
        total["negative_nodes"] += int((~labels).sum())
        total["directed_edge_columns"] += len(source)
        total["self_edge_columns"] += int((source == target).sum())
        total["duplicate_edge_columns"] += len(source) - sample["edge_index_g"].unique(dim=1).shape[1]
        total["isolated_nodes"] += int((degree == 0).sum())
        total["isolated_positive_nodes"] += int((labels & (degree == 0)).sum())
        total["positive_targets_with_neighbors"] += int(positive.sum())
        total["positive_targets_majority_negative"] += majority_negative
        for source_label, target_label, name in ((False, False, "negative_to_negative"),
                                                 (False, True, "negative_to_positive"),
                                                 (True, False, "positive_to_negative"),
                                                 (True, True, "positive_to_positive")):
            edge_classes[name] += int(((labels[source] == source_label) & (labels[target] == target_label)).sum())
        rows.append(dict(id=sample["id"], antigen_nodes=len(labels), positive_nodes=int(labels.sum()),
                         directed_edge_columns=len(source), epitope_prevalence=float(labels.double().mean()),
                         positive_neighbor_fraction_at_positive_targets=float(pos_values.mean()) if len(pos_values) else None,
                         positive_neighbor_fraction_at_negative_targets=float(neg_values.mean()) if len(neg_values) else None,
                         mean_incoming_degree=float(degree.double().mean()),
                         positive_targets_majority_negative_fraction=majority_negative/len(pos_values) if len(pos_values) else None))
    if not rows:
        raise ValueError("No training graphs supplied")
    def mean(values):
        return sum(values)/len(values) if values else None
    metrics = ("epitope_prevalence", "positive_neighbor_fraction_at_positive_targets",
               "positive_neighbor_fraction_at_negative_targets", "mean_incoming_degree",
               "positive_targets_majority_negative_fraction")
    macro = {name: mean([row[name] for row in rows if row[name] is not None]) for name in metrics}
    pooled = dict(epitope_prevalence=total["positive_nodes"]/total["antigen_nodes"],
                  positive_neighbor_fraction_at_positive_targets=mean(pooled_positive_fractions),
                  positive_neighbor_fraction_at_negative_targets=mean(pooled_negative_fractions),
                  mean_incoming_degree=total["directed_edge_columns"]/total["antigen_nodes"],
                  positive_targets_majority_negative_fraction=(total["positive_targets_majority_negative"] /
                      total["positive_targets_with_neighbors"]) if total["positive_targets_with_neighbors"] else None)
    return dict(counts=total, directed_edge_class_counts=edge_classes,
                macro_complex_means=macro, pooled_node_means=pooled, per_training_complex=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT/"data/processed/asep_surface.pt")
    parser.add_argument("--output", type=Path, default=ROOT/"results/asep_training_graph_diagnostics.json")
    args = parser.parse_args()
    bundle = torch.load(args.cache, weights_only=False, map_location="cpu")
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    training = [byid[identifier] for identifier in bundle["split"]["train"]]
    result = summarize(training)
    result.update(protocol="Seed-free descriptive diagnostics on the training split only; no predictions or nontraining label statistics",
                  definitions={
                      "positive": "Cached training labels.y_g == 1 (AsEP epitope definition)",
                      "graph": "Cached within-antigen edge_index_g; first row source, second row target; every column retained",
                      "positive_neighbor_fraction_at_positive_targets": "At each positive target with incoming edges, fraction of incoming source nodes that are positive",
                      "positive_neighbor_fraction_at_negative_targets": "Same incoming-positive fraction, restricted to negative targets with incoming edges",
                      "positive_targets_majority_negative_fraction": "Fraction of positive targets with incoming edges whose incoming-positive fraction is strictly less than 0.5; ties excluded",
                      "macro_complex_means": "First compute each statistic within each training complex, then average complexes equally; undefined class-specific complex means omitted",
                      "pooled_node_means": "Pool corresponding target nodes across training complexes before averaging; prevalence and degree use all training antigen nodes",
                      "isolation": "Targets with zero incoming degree are excluded from neighbor fractions and majority-negative fractions, and counted separately",
                      "edge_class_counts": "Directed message counts classified by training source label and training target label; no cross-partner edges used",
                      "randomness": "No sampling, RNG, training seed, fitted model, or prediction used",
                  },
                  provenance=dict(cache_path=str(args.cache.resolve()), cache_sha256=digest(args.cache),
                                  script_path=str(Path(__file__).resolve()), script_sha256=digest(__file__),
                                  training_ids=bundle["split"]["train"],
                                  source=bundle.get("source"), surface_source=bundle.get("surface_source")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({name: result[name] for name in ("counts", "macro_complex_means", "pooled_node_means")}, indent=2))


if __name__ == "__main__":
    main()
