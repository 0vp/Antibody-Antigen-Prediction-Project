"""Saved-prediction full-versus-selected backbone context ablation summary."""
from __future__ import annotations

import json
from pathlib import Path

from .development_summary import summarize
from .inner_split import digest

ROOT = Path(__file__).resolve().parents[2]


def main():
    output = ROOT/"results/mpnn_selected_context_summary.json"
    if output.exists():
        raise FileExistsError("Refusing to replace an ablation summary")
    split_path = ROOT/"results/sabdab_temporal_split.json"
    groups_path = ROOT/"results/sabdab_temporal_sequence_groups.json"
    split = json.loads(split_path.read_text())
    groups = json.loads(groups_path.read_text())["groups"]
    normalized = dict(complete=True, external_confirmation_evaluated=False,
        inference_ids=split["split"]["dev"], external_split_sha256=digest(split_path),
        external_cache_sha256=digest(ROOT/"data/processed/sabdab_temporal_surface.pt"), runs=[])
    sources = {}
    for seed in (7,17,27):
        for context, pattern, features in (
            ("full", "mpnn_surface_long_{seed}.json", "mpnn_inner_development.pt"),
            ("selected", "mpnn_selected_context_{seed}.json", "mpnn_selected_inner_development.pt")):
            path = ROOT/"results"/pattern.format(seed=seed)
            artifact = json.loads(path.read_text())
            if (not artifact["complete"] or artifact["external_confirmation_evaluated"]
                    or artifact["config"]["epochs"] != 24 or artifact["threads"] != 1
                    or artifact["external_cache_sha256"] != normalized["external_cache_sha256"]
                    or artifact["external_split_sha256"] != normalized["external_split_sha256"]
                    or artifact["feature_cache_sha256"] != digest(ROOT/"data/processed"/features)):
                raise ValueError("Invalid/changed development-only ablation inputs")
            if any(digest(ROOT/source) != sha for source,sha in artifact["hashes"].items()):
                raise ValueError("Frozen training source changed")
            rows = [row for row in artifact["runs"] if row["variant"] == "pretrained" and row["seed"] == seed]
            if len(rows) != 1 or digest(ROOT/rows[0]["checkpoint"]) != rows[0]["checkpoint_sha256"]:
                raise ValueError("Missing/changed selected pretrained checkpoint")
            sources[path.relative_to(ROOT).as_posix()] = digest(path)
            normalized["runs"].append(dict(rows[0], family="mpnn_context", variant=context))
    result = summarize([normalized], split, groups, "mpnn_context", ["selected", "full"], [7,17,27], baseline="selected")
    result["interpretation"] = ("Mechanism ablation only: full backbone has a positive mean advantage but mixed seed changes; "
                                 "this does not establish omitted body residues as the cause of transfer gains. No model is selected from this comparison.")
    result["provenance"] = dict(artifacts=sources, summary_source_sha256=digest(__file__),
        context_protocol_sha256=digest(ROOT/"results/mpnn_selected_context_protocol.json"),
        context_manifest_sha256=digest(ROOT/"results/mpnn_selected_context_manifest.json"),
        groups_sha256=digest(groups_path), normalized_predictions=normalized)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({key:result[key] for key in ("mean_ap", "paired_comparisons", "interpretation")}, indent=2))


if __name__ == "__main__":
    main()
