"""Tests for the benchmark metrics."""

import numpy as np
import pytest

from signpy.bench.metrics import (
    accuracy,
    bad_letter_acceptance_rate,
    cer,
    confusion_matrix,
    deform_frames,
    macro_accuracy,
    per_letter_accuracy,
)


def test_confusion_matrix_counts() -> None:
    matrix = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 2])
    assert matrix[0, 0] == 1
    assert matrix[0, 1] == 1
    assert matrix[1, 1] == 1
    assert matrix[1, 2] == 1
    assert matrix.sum() == 4


def test_confusion_matrix_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        confusion_matrix([0], [0, 1])


def test_accuracy_bounds() -> None:
    assert accuracy([0, 1, 2], [0, 1, 2]) == 1.0
    assert accuracy([0, 1, 2], [1, 1, 2]) == pytest.approx(2 / 3)
    assert accuracy([], []) == 0.0


def test_per_letter_and_macro_accuracy() -> None:
    y_true = [0, 0, 1, 1, 2]
    y_pred = [0, 1, 1, 1, 2]
    per_letter = per_letter_accuracy(y_true, y_pred, letters=["A", "B", "C"])
    assert per_letter["A"] == 0.5
    assert per_letter["B"] == 1.0
    assert per_letter["C"] == 1.0
    assert macro_accuracy(y_true, y_pred, letters=["A", "B", "C"]) == pytest.approx(5 / 6)


def test_macro_accuracy_ignores_absent_letters() -> None:
    assert macro_accuracy([0, 0], [0, 0], letters=["A", "B", "C"]) == 1.0


def test_deform_frames_keeps_shape_and_adds_noise() -> None:
    rng = np.random.default_rng(0)
    frames = np.ones((5, 21, 3))
    deformed = deform_frames(frames, rng, noise=0.1, dropout=0.0)
    assert deformed.shape == frames.shape
    assert not np.allclose(deformed, frames)


def test_deform_frames_dropout_zeroes_landmarks() -> None:
    rng = np.random.default_rng(1)
    frames = np.ones((50, 21, 3))
    deformed = deform_frames(frames, rng, noise=0.0, dropout=0.5)
    assert (deformed == 0.0).any()


def test_bad_letter_acceptance_rate_with_perfect_model() -> None:
    sequences = [np.ones((4, 21, 3)) * i for i in range(1, 4)]
    labels = [1, 2, 3]
    rate = bad_letter_acceptance_rate(lambda seq: int(round(seq.mean())), sequences, labels)
    assert rate == 1.0


def test_bad_letter_acceptance_rate_with_chance_model() -> None:
    sequences = [np.zeros((4, 21, 3)) for _ in range(10)]
    labels = [0] * 10
    rate = bad_letter_acceptance_rate(lambda seq: 7, sequences, labels)
    assert rate == 0.0
    with pytest.raises(ValueError, match="same length"):
        bad_letter_acceptance_rate(lambda seq: 0, sequences, labels[:5])


def test_cer_perfect_and_empty() -> None:
    assert cer(["BONJOUR", "LSF"], ["BONJOUR", "LSF"]) == 0.0
    assert cer([], []) == 0.0


def test_cer_counts_edits() -> None:
    # "ABC" -> "AB" is one deletion; "DEF" -> "XYZ" is three substitutions.
    assert cer(["ABC", "DEF"], ["AB", "XYZ"]) == pytest.approx(4 / 6)


def test_cer_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        cer(["A"], ["A", "B"])
