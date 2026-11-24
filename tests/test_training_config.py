"""Merging a checkpoint's configuration with the one an evaluation asked for.

This boundary is easy to get wrong in a way nothing downstream reveals: an evaluation
setting silently taken from the checkpoint produces a perfectly well-formed result file
describing a different experiment than the one requested.
"""

import pytest

from training.train import EVALUATION_FIELDS, RunConfig, evaluation_config


def configs(**current):
    saved = RunConfig(
        data_root="/trained/on",
        run_dir="/trained/run",
        width=64,
        encoder_layers=2,
        branches="atomic+surface",
        rsa_threshold=None,
        label_policy="observed",
        pretrained_encoder="/trained/model.pt",
        random_atomic_config=None,
    )
    asked = RunConfig(data_root="/scoring/on", run_dir="/scoring/run", **current)
    return saved, asked


def test_the_rsa_threshold_comes_from_the_evaluation():
    """The regression this test exists for: a filter that silently did nothing."""
    merged = evaluation_config(*configs(rsa_threshold=0.15))
    assert merged.rsa_threshold == 0.15


def test_an_absent_threshold_is_not_inherited_from_the_checkpoint():
    """Asking for no filter must not pick up one the training run happened to use."""
    saved, asked = configs(rsa_threshold=None)
    saved = type(saved)(**{**vars(saved), "rsa_threshold": 0.15})
    assert evaluation_config(saved, asked).rsa_threshold is None


def test_model_defining_settings_come_from_the_checkpoint():
    """Rebuilding a different architecture would fail to load the saved weights."""
    merged = evaluation_config(*configs(width=999, encoder_layers=99, branches="surface"))
    assert merged.width == 64
    assert merged.encoder_layers == 2
    assert merged.branches == "atomic+surface"


def test_the_data_being_scored_comes_from_the_evaluation():
    merged = evaluation_config(*configs(label_policy="strict", cohort="/a/cohort.json"))
    assert merged.data_root == "/scoring/on"
    assert merged.label_policy == "strict"
    assert merged.cohort == "/a/cohort.json"


def test_fresh_initialisation_is_disabled_so_the_checkpoint_supplies_the_weights():
    merged = evaluation_config(*configs())
    assert merged.pretrained_encoder is None
    assert merged.random_atomic_config is None


@pytest.mark.parametrize("field", EVALUATION_FIELDS)
def test_every_declared_evaluation_field_is_actually_carried_over(field):
    """The list and the behaviour must not drift apart."""
    saved, asked = configs()
    merged = evaluation_config(saved, asked)
    assert getattr(merged, field) == getattr(asked, field), field
