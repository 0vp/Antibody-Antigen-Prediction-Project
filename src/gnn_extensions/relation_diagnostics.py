"""Training-only descriptive evidence for distinct sequence edge relations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .geometry_experiment import file_digest
from .inner_split import load_group_split
from .sequence_annotations import sequence_relations


ROOT = Path(__file__).resolve().parents[2]


def main():
    cache = ROOT/"data/processed/asep_surface.pt"
    split_path = ROOT/"results/asep_inner_antigen_split.json"
    annotation_path = ROOT/"results/asep_sequence_positions.json"
    output = ROOT/"results/asep_inner_training_relation_diagnostics.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite training diagnostics")
    bundle = torch.load(cache, weights_only=False, map_location="cpu")
    split = load_group_split(split_path, bundle)
    annotation = json.loads(annotation_path.read_text(encoding="utf8"))
    byid = {sample["id"]: sample for sample in bundle["samples"]}
    records = {name: dict(directed_edges=0, edge_label_counts_00_01_10_11=[0]*4,
                          complexes_with_eligible_positive_query=0, positive_node_neighbor_fraction=[]) 
               for name in ("nonlocal_spatial", "sequence_gap1", "sequence_gap2")}
    for identifier in split["train"]:
        sample, info = byid[identifier], annotation["samples"][identifier]
        positions = torch.tensor(info["seqpos_g"], dtype=torch.long)
        chains = torch.tensor(info["chain_g"], dtype=torch.long)
        edges, y = sample["edge_index_g"], sample["labels"]["y_g"]
        relations = sequence_relations(positions, chains, edges)
        for index, record in enumerate(records.values()):
            source, target = edges[:, relations == index]
            record["directed_edges"] += len(source)
            counts = torch.bincount((2*y[source]+y[target]).long(), minlength=4)
            record["edge_label_counts_00_01_10_11"] = [a+b for a, b in zip(record["edge_label_counts_00_01_10_11"], counts.tolist())]
            degree = torch.bincount(target, minlength=len(y)).to(y.dtype)
            fraction = y.new_zeros(len(y)).index_add_(0, target, y[source])/degree.clamp_min(1)
            selected = (y > .5) & (degree > 0)
            if selected.any():
                record["complexes_with_eligible_positive_query"] += 1
                record["positive_node_neighbor_fraction"].append(float(fraction[selected].mean()))
    for record in records.values():
        values = record.pop("positive_node_neighbor_fraction")
        record["macro_positive_neighbor_fraction_at_positive_queries"] = float(np.mean(values))
    result = dict(protocol="Descriptive diagnostics use only inner training labels; no validation/test labels or predictions inspected",
                  training_complexes=len(split["train"]), training_ids=split["train"], relations=records,
                  definitions=dict(relations="Exclusive existing intra-antigen edge classes: same-chain full-SEQRES absolute gap1/gap2, otherwise spatial0; no edges added",
                                   edge_labels="Directed edge counts in order source/target labels00,01,10,11",
                                   macro_positive_neighbor_fraction="For each complex and relation, mean fraction of incoming positive neighbors across positive query nodes with >=1 edge of this relation; then equally average eligible complex means",
                                   caution="Different neighborhood label composition motivates relation-aware messages; it is not an improvement estimate or causal proof."),
                  provenance=dict(cache_sha256=file_digest(cache), inner_split_sha256=file_digest(split_path),
                                  annotation_sha256=file_digest(annotation_path), script_sha256=file_digest(__file__),
                                  sequence_annotations_script_sha256=file_digest(ROOT/"src/gnn_extensions/sequence_annotations.py")))
    output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps({"path": str(output), "relations": records}, indent=2))


if __name__ == "__main__":
    main()
