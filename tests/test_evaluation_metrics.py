"""AUC-ROC and balanced accuracy, the two columns the SurfBind table leads with.

Expected values are computed by hand rather than against scikit-learn, which is not a
dependency of this project. The agreement with scikit-learn was checked separately over
300 random cases including heavy ties; these tests pin the behaviour that check relied
on, above all that tied scores resolve as one decision point.
"""

import math

import numpy as np
import pytest

from evaluation.metrics import balanced_accuracy, roc_auc


def test_perfect_ranking_scores_one():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([True, True, False, False])
    assert roc_auc(scores, labels) == pytest.approx(1.0)


def test_reversed_ranking_scores_zero():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([True, True, False, False])
    assert roc_auc(scores, labels) == pytest.approx(0.0)


def test_a_constant_score_is_exactly_chance():
    """The property that matters: a model emitting one number must not look skilful."""
    labels = np.array([True] * 7 + [False] * 23)
    assert roc_auc(np.full(labels.size, 0.42), labels) == pytest.approx(0.5)


def test_ties_resolve_as_one_decision_point():
    """Two positives and two negatives sharing a score give exactly one half."""
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([True, False, True, False])
    assert roc_auc(scores, labels) == pytest.approx(0.5)


def test_partial_separation_matches_the_rank_definition():
    """AUC-ROC equals the probability a random positive outranks a random negative."""
    scores = np.array([0.9, 0.4, 0.6, 0.1])
    labels = np.array([True, True, False, False])
    positives, negatives = scores[labels], scores[~labels]
    expected = np.mean(
        [1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives]
    )
    assert roc_auc(scores, labels) == pytest.approx(expected)


def test_roc_is_undefined_without_both_classes():
    scores = np.array([0.3, 0.7])
    assert math.isnan(roc_auc(scores, np.array([True, True])))
    assert math.isnan(roc_auc(scores, np.array([False, False])))


def test_balanced_accuracy_averages_the_two_rates():
    """Three of four positives and six of eight negatives: (0.75 + 0.75) / 2."""
    scores = np.array([0.9, 0.8, 0.7, 0.1] + [0.9, 0.8] + [0.1] * 6)
    labels = np.array([True] * 4 + [False] * 8)
    assert balanced_accuracy(scores, labels, 0.5) == pytest.approx(0.75)


def test_balanced_accuracy_ignores_class_imbalance():
    """Predicting everything negative must score 0.5, not the majority rate."""
    labels = np.array([True] * 2 + [False] * 98)
    assert balanced_accuracy(np.zeros(labels.size), labels, 0.5) == pytest.approx(0.5)


def test_balanced_accuracy_is_undefined_without_both_classes():
    scores = np.array([0.9, 0.1])
    assert math.isnan(balanced_accuracy(scores, np.array([True, True]), 0.5))
    assert math.isnan(balanced_accuracy(scores, np.array([False, False]), 0.5))
