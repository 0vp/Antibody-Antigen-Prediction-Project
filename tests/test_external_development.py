import pytest

from gnn_extensions.external_development import development_samples


def test_external_development_never_selects_confirmation_examples():
    confirmation = {"id": "c", "labels": object()}
    bundle = {"samples": [{"id": "a"}, confirmation, {"id": "b"}]}
    frozen = {"split": {"dev": ["b", "a"], "test": ["c"]}}
    selected = development_samples(bundle, frozen)
    assert [sample["id"] for sample in selected] == ["b", "a"]
    assert all(sample is not confirmation for sample in selected)


def test_external_split_overlap_duplicate_and_unrecorded_exclusions_fail():
    bundle = {"samples": [{"id": "a"}, {"id": "b"}]}
    with pytest.raises(ValueError, match="Malformed"):
        development_samples(bundle, {"split": {"dev": ["a"], "test": ["a", "b"]}})
    with pytest.raises(ValueError, match="frozen cohort"):
        development_samples(bundle, {"split": {"dev": ["a"], "test": ["b", "c"]}})
    with pytest.raises(ValueError, match="Duplicate"):
        development_samples({"samples": [{"id": "a"}, {"id": "a"}]},
                            {"split": {"dev": ["a"], "test": ["b"]}})
