"""Exact fresh sequence groups and prediction provenance are mandatory."""
import copy

import numpy as np
import pytest

from gnn_extensions.development_summary import summarize


def fixture():
    ids = ["pdb_000000aa-H-A", "pdb_000000ab-H-A", "pdb_000000ac-H-A"]
    split = {"split": {"dev": ids, "test": ["pdb_000000zz-H-A"]}}
    groups = {identifier: group for identifier, group in zip(ids, ["one", "one", "two"])}
    artifact = dict(complete=True, external_confirmation_evaluated=False, inference_ids=ids,
                    external_cache_sha256="cache", external_split_sha256="split", runs=[])
    for seed in (7, 17):
        for variant in ("baseline", "graph"):
            offset = .1 if variant == "graph" else 0
            values = np.array([.1, .2, .3])+offset+(.02 if seed == 17 else 0)
            artifact["runs"].append(dict(family="geometry", variant=variant, seed=seed,
                                         development={"per_complex": [dict(id=key, ap=float(value)) for key, value in zip(ids, values)]}))
    return artifact, split, groups


def run(artifact, split, groups):
    return summarize([artifact], split, groups, "geometry", ["baseline", "graph"], [7, 17], draws=500)


def test_explicit_sequence_clusters_and_seed_averaged_paired_point():
    artifact, split, groups = fixture()
    result = run(artifact, split, groups)
    assert result["exact_antigen_sequence_clusters"] == 2  # Never one common 'pdb_' prefix.
    assert result["mean_ap"]["baseline"] == pytest.approx(.21)
    comparison = result["paired_comparisons"]["graph_minus_baseline"]
    assert comparison["delta"] == pytest.approx(.1)
    assert comparison["ci95"] == pytest.approx([.1, .1])
    assert comparison["seed_deltas"] == pytest.approx({"7": .1, "17": .1})


@pytest.mark.parametrize("field,value,match", [("complete", False, "completed"),
                                               ("external_confirmation_evaluated", True, "development-only")])
def test_confirmation_or_incomplete_artifacts_rejected(field, value, match):
    artifact, split, groups = fixture()
    artifact[field] = value
    with pytest.raises(ValueError, match=match):
        run(artifact, split, groups)


def test_missing_duplicate_unknown_groups_and_confirmation_ids_rejected():
    artifact, split, groups = fixture()
    missing = copy.deepcopy(artifact)
    missing["runs"].pop()
    with pytest.raises(ValueError, match="Missing"):
        run(missing, split, groups)
    duplicate = copy.deepcopy(artifact)
    duplicate["runs"].append(duplicate["runs"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        run(duplicate, split, groups)
    with pytest.raises(ValueError, match="explicit"):
        run(artifact, split, {})
    artifact["inference_ids"] = split["split"]["dev"]+split["split"]["test"]
    with pytest.raises(ValueError, match="cohort"):
        run(artifact, split, groups)


def test_per_model_evaluable_population_and_cache_consistency_enforced():
    artifact, split, groups = fixture()
    artifact["runs"][0]["development"]["per_complex"][0]["ap"] = None
    with pytest.raises(ValueError, match="evaluable"):
        run(artifact, split, groups)
    first, split, groups = fixture()
    second = copy.deepcopy(first)
    second["external_cache_sha256"] = "other-cache"
    with pytest.raises(ValueError, match="different"):
        summarize([first, second], split, groups, "geometry", ["baseline", "graph"], [7, 17], draws=500)
