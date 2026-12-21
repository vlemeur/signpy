"""Metrics for the fingerspelling benchmark (numpy only).

Every metric is computed from ``(y_true, y_pred)`` label index pairs. The
caller labels each number with its bench and split: a number without its
split is not a result.
"""

from collections.abc import Sequence

import numpy as np

from signpy.bench.dataset import LETTER_TO_INDEX, LETTERS, NUM_CLASSES


def _check(y_true: Sequence[int], y_pred: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return the label pairs as arrays, rejecting empty or mismatched input."""
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.shape != pred.shape:
        msg = f"Label count mismatch: {true.shape} vs {pred.shape}."
        raise ValueError(msg)
    if len(true) == 0:
        msg = "Cannot score an empty split."
        raise ValueError(msg)
    return true, pred


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Return the top-1 accuracy."""
    true, pred = _check(y_true, y_pred)
    return float((true == pred).mean())


def per_letter_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    """Return the top-1 accuracy of each letter present in ``y_true``."""
    true, pred = _check(y_true, y_pred)
    scores = {}
    for letter in LETTERS:
        index = LETTER_TO_INDEX[letter]
        mask = true == index
        if mask.any():
            scores[letter] = float((pred[mask] == index).mean())
    return scores


def macro_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Return the unweighted mean of the per-letter accuracies.

    Letters absent from ``y_true`` are excluded: their accuracy is undefined,
    not zero. This keeps the macro honest on imbalanced splits.
    """
    scores = per_letter_accuracy(y_true, y_pred)
    return float(np.mean(list(scores.values())))


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int]) -> np.ndarray:
    """Return the 26x26 confusion matrix: rows are true letters, columns predicted."""
    true, pred = _check(y_true, y_pred)
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    np.add.at(matrix, (true, pred), 1)
    return matrix
