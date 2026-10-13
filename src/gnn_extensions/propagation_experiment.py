"""Validation-only posterior graph propagation pilot, without test access."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .asep_experiment import inputs
from .geometry_surface import GeometrySurfaceModel
from .graph_propagation import propagate
from .inner_split import load_group_split
from .models import load_upstream_encoder


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"results/geometry_grouped_validation_7.json")
    parser.add_argument("--split", type=Path, default=ROOT/"results/asep_inner_antigen_split.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results/propagation_grouped_validation_7.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cache = ROOT/"data/processed/asep_surface.pt"
    data = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(args.split, data)
    byid = {sample["id"]: sample for sample in data["samples"]}
    samples = [byid[i] for i in split["val"]]
    artifact = json.loads(args.run.read_text())
    if artifact["split"] != split:
        raise ValueError("Checkpoint was selected on different validation IDs")
    run = next(row for row in artifact["runs"] if row["variant"] == "baseline")
    if any(digest(ROOT/path) != sha for path, sha in artifact["hashes"].items()):
        raise ValueError("Checkpoint source changed")
    encoder = load_upstream_encoder(ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py")
    model = GeometrySurfaceModel(encoder, "baseline", artifact["config"]["dim"]).eval()
    model.load_state_dict(torch.load(run["checkpoint"], weights_only=True, map_location="cpu"))
    predictions = [model(inputs(sample))["node"] for sample in samples]
    baseline = float(np.mean([average_precision_score(s["labels"]["y_g"], p.sigmoid())
                              for s, p in zip(samples, predictions) if s["labels"]["y_g"].sum()]))
    results = []
    for domain in ("probability", "logit"):
        for scale in (4., 8., 16., 1.e6):
            for restart in (.1, .25, .5, .75, .9):
                rows = []
                for sample, logits in zip(samples, predictions):
                    score = logits.sigmoid() if domain == "probability" else logits
                    predicted = propagate(score, sample["edge_index_g"], sample["node_pos_g"], restart, 10, scale)
                    y = sample["labels"]["y_g"]
                    if y.sum():
                        rows.append(dict(id=sample["id"], ap=float(average_precision_score(y, predicted))))
                results.append(dict(domain=domain, distance_scale=scale, restart=restart, steps=10,
                                    ap=float(np.mean([r["ap"] for r in rows])), per_complex=rows))
    best = max(results, key=lambda row: row["ap"])
    output = dict(protocol="Exploratory validation-only fixed propagation grid; not an independent confirmation or full SurfBind",
                  split=split, baseline_ap=baseline, best_validation_configuration=best,
                  selection_grid_size=len(results), grid=results,
                  sources={str(path.relative_to(ROOT)): digest(path) for path in (
                      Path(__file__), ROOT/"src/gnn_extensions/graph_propagation.py", args.run, args.split)},
                  checkpoint_sha256=digest(run["checkpoint"]), dataset_cache_sha256=digest(cache))
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(dict(baseline_ap=baseline, best_ap=best["ap"], delta=best["ap"]-baseline,
                          configuration={k:v for k,v in best.items() if k not in ("per_complex", "ap")}), indent=2))


if __name__ == "__main__":
    main()
