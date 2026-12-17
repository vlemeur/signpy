"""Evaluation metrics for the fingerspelling (dactylologie) benchmark.

Backed by scikit-learn (confusion matrix, accuracies) and jiwer (CER) instead
of hand-rolled numpy. Every reported number names its bench and its split; the
functions here are pure so the bench runner can attach that context.
"""

from collections.abc import Callable, Sequence

import jiwer
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
)
from sklearn.metrics import (
    confusion_matrix as sklearn_confusion_matrix,
)

from signpy.bench.dataset import LETTERS, NUM_CLASSES


def _check_same_length(y_true: Sequence[int], y_pred: Sequence[int]) -> None:
    if len(y_true) != len(y_pred):
        msg = "y_true and y_pred must have the same length."
        raise ValueError(msg)


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Return the ``(num_classes, num_classes)`` confusion matrix, rows = truth."""
    _check_same_length(y_true, y_pred)
    return sklearn_confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Return the top-1 accuracy."""
    _check_same_length(y_true, y_pred)
    if not y_true:
        return 0.0
    return float(accuracy_score(y_true, y_pred))


def per_letter_accuracy(
    y_true: Sequence[int], y_pred: Sequence[int], letters: Sequence[str] = LETTERS
) -> dict[str, float]:
    """Return the top-1 accuracy (recall) of each letter, 0.0 when absent."""
    _check_same_length(y_true, y_pred)
    recalls = recall_score(
        y_true, y_pred, labels=list(range(len(letters))), average=None, zero_division=0
    )
    return {letter: float(recall) for letter, recall in zip(letters, recalls, strict=True)}


def macro_accuracy(
    y_true: Sequence[int], y_pred: Sequence[int], letters: Sequence[str] = LETTERS
) -> float:
    """Return the unweighted mean of per-letter accuracies over letters present."""
    _check_same_length(y_true, y_pred)
    if not y_true:
        return 0.0
    return float(balanced_accuracy_score(y_true, y_pred))


def deform_frames(
    frames: np.ndarray, rng: np.random.Generator, noise: float = 0.05, dropout: float = 0.1
) -> np.ndarray:
    """Voluntarily corrupt a normalized sequence (noise + landmark dropout).

    Used to measure the bad-letter acceptance rate: how often a model keeps
    predicting the original (wrong) letter on a degraded input.
    """
    deformed = frames + rng.normal(size=frames.shape) * noise
    mask = rng.random(size=frames.shape[:2]) > dropout
    return deformed * mask[:, :, None]


def bad_letter_acceptance_rate(
    predict: Callable[[np.ndarray], int],
    sequences: Sequence[np.ndarray],
    labels: Sequence[int],
    seed: int = 0,
) -> float:
    """Return the share of deformed inputs still predicted as their original label."""
    if len(sequences) != len(labels):
        msg = "sequences and labels must have the same length."
        raise ValueError(msg)
    if not sequences:
        return 0.0
    rng = np.random.default_rng(seed)
    accepted = sum(
        1
        for sequence, label in zip(sequences, labels, strict=True)
        if predict(deform_frames(sequence, rng)) == label
    )
    return accepted / len(sequences)


def cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Return the Character Error Rate over spelled words, via jiwer (for the CTC approach only).

    Each word is a string of letters, passed as one "sentence" so no space is
    counted; jiwer aggregates the edit distance over every word.
    """
    if len(references) != len(hypotheses):
        msg = "references and hypotheses must have the same length."
        raise ValueError(msg)
    if not references:
        return 0.0
    result = jiwer.cer(list(references), list(hypotheses))
    if not isinstance(result, float):
        msg = "jiwer.cer returned a detailed report instead of a float."
        raise TypeError(msg)
    return result
