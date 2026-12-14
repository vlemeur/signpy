"""Evaluation metrics for the fingerspelling (dactylologie) benchmark.

Every reported number names its bench and its split; the functions here
are pure so the bench runner can attach that context.
"""

from collections.abc import Callable, Sequence

import numpy as np

from signpy.bench.dataset import LETTERS, NUM_CLASSES


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Return the ``(num_classes, num_classes)`` confusion matrix, rows = truth."""
    if len(y_true) != len(y_pred):
        msg = "y_true and y_pred must have the same length."
        raise ValueError(msg)
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for truth, pred in zip(y_true, y_pred, strict=True):
        matrix[truth, pred] += 1
    return matrix


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Return the top-1 accuracy."""
    if len(y_true) != len(y_pred):
        msg = "y_true and y_pred must have the same length."
        raise ValueError(msg)
    if not y_true:
        return 0.0
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def per_letter_accuracy(
    y_true: Sequence[int], y_pred: Sequence[int], letters: Sequence[str] = LETTERS
) -> dict[str, float]:
    """Return the top-1 accuracy of each letter (0.0 when the letter is absent)."""
    matrix = confusion_matrix(y_true, y_pred, num_classes=len(letters))
    result = {}
    for index, letter in enumerate(letters):
        support = matrix[index].sum()
        result[letter] = float(matrix[index, index] / support) if support else 0.0
    return result


def macro_accuracy(
    y_true: Sequence[int], y_pred: Sequence[int], letters: Sequence[str] = LETTERS
) -> float:
    """Return the unweighted mean of per-letter accuracies over letters present."""
    matrix = confusion_matrix(y_true, y_pred, num_classes=len(letters))
    scores = [
        matrix[index, index] / matrix[index].sum()
        for index in range(len(letters))
        if matrix[index].sum() > 0
    ]
    return float(np.mean(scores)) if scores else 0.0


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


def _levenshtein(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Return the Levenshtein edit distance between two token sequences."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, start=1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, start=1):
            cost = 0 if ref_token == hyp_token else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Return the Character Error Rate over spelled words (for M4 only).

    Each word is a string of letters; the error rate is the total edit
    distance divided by the total number of reference letters.
    """
    if len(references) != len(hypotheses):
        msg = "references and hypotheses must have the same length."
        raise ValueError(msg)
    total_edits = sum(
        _levenshtein(list(ref), list(hyp)) for ref, hyp in zip(references, hypotheses, strict=True)
    )
    total_chars = sum(len(ref) for ref in references)
    return float(total_edits / total_chars) if total_chars else 0.0
