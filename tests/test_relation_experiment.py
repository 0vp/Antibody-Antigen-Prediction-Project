"""Input-only metadata attachment and retired-test exclusion."""
import pytest
import torch

from gnn_extensions.relation_experiment import annotated_sets


def fixture():
    bundle = dict(samples=[dict(id=name, x_g=torch.zeros(n, 480), labels={"y_g": torch.ones(n)})
                           for name, n in (("a", 3), ("b", 2), ("c", 1))],
                  split={"train": ["a"], "val": ["b"], "test": ["c"]})
    metadata = {"samples": {name: {"seqpos_g": list(range(n)), "chain_g": [0]*n}
                            for name, n in (("a", 3), ("b", 2), ("c", 1))}}
    return bundle, metadata


def test_metadata_attachment_preserves_inputs_and_does_not_mutate_cache():
    bundle, metadata = fixture()
    sets = annotated_sets(bundle, {"train": ["a"], "val": ["b"]}, metadata)
    assert sets["train"][0]["seqpos_g"].dtype == torch.long
    assert sets["train"][0]["labels"] is bundle["samples"][0]["labels"]
    assert sets["train"][0]["x_g"] is bundle["samples"][0]["x_g"]
    assert "seqpos_g" not in bundle["samples"][0]
    assert len(sets["val"][0]["seqpos_g"]) == len(sets["val"][0]["x_g"])


def test_invalid_annotations_and_retired_test_are_rejected():
    bundle, metadata = fixture()
    with pytest.raises(ValueError, match="Retired official test"):
        annotated_sets(bundle, {"train": ["a", "c"], "val": ["b"]}, metadata)
    metadata["samples"]["a"]["seqpos_g"] = [0]
    with pytest.raises(ValueError, match="do not align"):
        annotated_sets(bundle, {"train": ["a"], "val": ["b"]}, metadata)
