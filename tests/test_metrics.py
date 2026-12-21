"""Tests for the benchmark metrics."""

import pytest

from signpy.bench.metrics import accuracy, confusion_matrix, macro_accuracy, per_letter_accuracy


def test_accuracy_perfect_and_half() -> None:
    assert accuracy([0, 1, 2], [0, 1, 2]) == 1.0
    assert accuracy([0, 1, 2, 3], [0, 1, 0, 0]) == 0.5


def test_accuracy_rejects_empty_or_mismatched_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        accuracy([], [])
    with pytest.raises(ValueError, match="mismatch"):
        accuracy([0], [0, 1])


def test_macro_differs_from_accuracy_on_imbalanced_letters() -> None:
    y_true = [0] * 9 + [1]
    y_pred = [0] * 10  # every B is missed
    assert accuracy(y_true, y_pred) == 0.9
    assert macro_accuracy(y_true, y_pred) == pytest.approx(0.5)  # A: 1.0, B: 0.0


def test_per_letter_accuracy_only_covers_present_letters() -> None:
    scores = per_letter_accuracy([0, 0, 1], [0, 1, 1])
    assert scores == {"A": 0.5, "B": 1.0}


def test_confusion_matrix_rows_true_columns_predicted() -> None:
    matrix = confusion_matrix([0, 0, 1], [0, 1, 1])
    assert matrix.shape == (26, 26)
    assert matrix[0, 0] == 1  # A predicted A
    assert matrix[0, 1] == 1  # A predicted B
    assert matrix[1, 1] == 1  # B predicted B
    assert matrix.sum() == 3
