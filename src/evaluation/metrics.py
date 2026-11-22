"""Pooled and per-example metrics for imbalanced residue labels.

AUPRC (average precision) is the primary metric. Everything here is NumPy so
evaluation does not depend on the training framework, and every reported number
carries its support and coverage: a metric over a positive-only mask is not a
claim about negative-class performance.

Per-example metrics are undefined when an example has no positive or no
negative under the chosen mask. The convention is explicit: such examples are
excluded from the per-example mean and counted in ``coverage``, never silently
dropped and never replaced by zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _tie_groups(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descending sort order and the last index of each equal-score group.

    Tied scores must be resolved as one decision point. Ranking them by label
    order would let a model that emits a constant score score well.
    """
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    boundaries = np.flatnonzero(np.diff(ordered)) if ordered.size > 1 else np.empty(0, dtype=int)
    return order, np.append(boundaries, ordered.size - 1)


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the precision-recall curve, matching the step-wise AP estimator."""
    labels = labels.astype(bool)
    positives = int(labels.sum())
    if positives == 0 or positives == labels.size:
        return float("nan")
    order, last = _tie_groups(scores)
    ranked = labels[order]
    true_positive = np.cumsum(ranked)[last]
    predicted = (last + 1).astype(np.float64)
    precision = true_positive / predicted
    recall = true_positive / positives
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve, with tied scores resolved as one decision point.

    Reported because the SurfBind paper's table leads with AUC-ROC; our own headline
    stays average precision, which is the more honest summary at this class balance
    (epitope residues are roughly 9% of those scored).
    """
    labels = labels.astype(bool)
    positives = int(labels.sum())
    negatives = labels.size - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order, last = _tie_groups(scores)
    ranked = labels[order]
    true_positive = np.append(0.0, np.cumsum(ranked)[last])
    false_positive = np.append(0.0, np.cumsum(~ranked)[last])
    # Trapezoid over the tie-collapsed curve, so a constant score scores 0.5.
    return float(
        np.sum(np.diff(false_positive) * (true_positive[1:] + true_positive[:-1]) / 2.0)
        / (positives * negatives)
    )


def balanced_accuracy(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> float:
    """Mean of sensitivity and specificity, the paper's BAcc column."""
    tp, fp, fn, tn = confusion(scores, labels, threshold)
    if tp + fn == 0 or tn + fp == 0:
        return float("nan")
    return float(0.5 * (tp / (tp + fn) + tn / (tn + fp)))


def confusion(
    scores: np.ndarray, labels: np.ndarray, threshold: float
) -> tuple[int, int, int, int]:
    predicted = scores >= threshold
    labels = labels.astype(bool)
    tp = int(np.sum(predicted & labels))
    fp = int(np.sum(predicted & ~labels))
    fn = int(np.sum(~predicted & labels))
    tn = int(np.sum(~predicted & ~labels))
    return tp, fp, fn, tn


def f1_score(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> float:
    tp, fp, fn, _ = confusion(scores, labels, threshold)
    denominator = 2 * tp + fp + fn
    return float("nan") if denominator == 0 else 2.0 * tp / denominator


def mcc(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> float:
    tp, fp, fn, tn = confusion(scores, labels, threshold)
    numerator = tp * tn - fp * fn
    denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return float("nan") if denominator == 0 else float(numerator / denominator)


def best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Threshold maximizing pooled F1, selected on validation data only."""
    labels = labels.astype(bool)
    if labels.sum() == 0:
        return 0.5, float("nan")
    order, last = _tie_groups(scores)
    ranked = labels[order]
    # Each candidate threshold predicts a whole tie group positive, never part of one.
    true_positive = np.cumsum(ranked)[last]
    predicted = (last + 1).astype(np.float64)
    f1 = 2 * true_positive / (predicted + labels.sum())
    best = int(np.argmax(f1))
    return float(scores[order][last[best]]), float(f1[best])


@dataclass
class ScoreCollector:
    """Accumulates per-example masked scores for pooled and per-example metrics."""

    scores: list[np.ndarray] = field(default_factory=list)
    labels: list[np.ndarray] = field(default_factory=list)

    def add(self, scores: np.ndarray, labels: np.ndarray) -> None:
        self.scores.append(np.asarray(scores, dtype=np.float64).ravel())
        self.labels.append(np.asarray(labels, dtype=bool).ravel())

    def pooled(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.scores:
            return np.zeros(0), np.zeros(0, dtype=bool)
        return np.concatenate(self.scores), np.concatenate(self.labels)

    def summary(self, prefix: str, threshold: float | None = None) -> dict[str, float]:
        """Pooled AUPRC/F1/MCC plus the mean of defined per-example AUPRCs."""
        scores, labels = self.pooled()
        examples = len(self.scores)
        if scores.size == 0:
            return {f"{prefix}_examples": 0.0}

        if threshold is None:
            threshold, _ = best_f1_threshold(scores, labels)
        per_example = [
            value
            for score, label in zip(self.scores, self.labels, strict=True)
            if not np.isnan(value := average_precision(score, label))
        ]
        per_example_roc = [
            value
            for score, label in zip(self.scores, self.labels, strict=True)
            if not np.isnan(value := roc_auc(score, label))
        ]
        return {
            f"{prefix}_auprc": average_precision(scores, labels),
            f"{prefix}_f1": f1_score(scores, labels, threshold),
            f"{prefix}_mcc": mcc(scores, labels, threshold),
            # The paper's two remaining columns, so its table and ours can be put side
            # by side once the protocols are matched.
            f"{prefix}_auroc": roc_auc(scores, labels),
            f"{prefix}_bacc": balanced_accuracy(scores, labels, threshold),
            f"{prefix}_auroc_per_example": (
                float(np.mean(per_example_roc)) if per_example_roc else float("nan")
            ),
            f"{prefix}_threshold": float(threshold),
            f"{prefix}_auprc_per_example": (
                float(np.mean(per_example)) if per_example else float("nan")
            ),
            # Share of examples where a per-example AUPRC is defined at all.
            f"{prefix}_auprc_coverage": len(per_example) / examples,
            f"{prefix}_examples": float(examples),
            f"{prefix}_residues": float(scores.size),
            f"{prefix}_positives": float(labels.sum()),
            f"{prefix}_positive_rate": float(labels.mean()),
        }
