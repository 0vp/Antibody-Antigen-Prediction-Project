import hashlib
import json

import pytest

from gnn_extensions.inner_split import make_group_split, load_group_split


def test_group_selection_is_deterministic_complete_and_identity_disjoint():
    groups = {"a": "same", "b": "same", "c": "second", "d": "third", "e": "fourth"}
    ids = list(groups)
    split = make_group_split(ids, groups, .4, 17)
    assert split == make_group_split(ids, groups, .4, 17)
    assert set(split["train"]+split["val"]) == set(ids)
    assert not {groups[i] for i in split["train"]}.intersection(groups[i] for i in split["val"])
    assert ("a" in split["val"]) == ("b" in split["val"])


@pytest.mark.parametrize("ids,groups,fraction", [([], {}, .2), (["a", "a"], {"a": "x"}, .2),
                                                 (["a", "b"], {"a": "x", "b": "x"}, .2),
                                                 (["a", "b"], {"a": "x", "b": "y"}, 1.)])
def test_invalid_group_selection_is_rejected(ids, groups, fraction):
    with pytest.raises(ValueError):
        make_group_split(ids, groups, fraction)


def test_saved_split_verified_against_eligible_ids_and_group_hash(tmp_path):
    groups = {"a": "x", "b": "x", "c": "y", "d": "z", "retired": "r"}
    grouping = tmp_path/"groups.json"
    grouping.write_text(json.dumps(dict(groups=groups)))
    eligible = ["a", "b", "c", "d"]
    artifact = dict(pool="train", validation_fraction=.34, split_seed=12,
                    split=make_group_split(eligible, groups, .34, 12),
                    provenance=dict(grouping_sha256=hashlib.sha256(grouping.read_bytes()).hexdigest()))
    path = tmp_path/"inner.json"
    path.write_text(json.dumps(artifact))
    bundle = dict(split=dict(train=eligible, val=["other"], test=["retired"]))
    assert load_group_split(path, bundle, grouping) == artifact["split"]
    artifact["split"]["val"].append("retired")
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="partition its eligible pool"):
        load_group_split(path, bundle, grouping)
