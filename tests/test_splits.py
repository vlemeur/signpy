"""Tests for the frozen signer-level split rule."""

import pytest

from signpy.bench.splits import (
    MIN_HELD_OUT_SIGNERS,
    MIN_TRAIN_SIGNERS,
    SPLITS,
    assign_splits,
    check_video_integrity,
    normalize_signer,
    split_for_signer,
    validate_split_counts,
)

SIGNERS = [f"signer-{index + 1:02d}" for index in range(20)]


def test_split_is_deterministic() -> None:
    assert split_for_signer("Chaîne LSF Exemple") == split_for_signer("Chaîne LSF Exemple")


def test_normalization_makes_case_and_space_invariant() -> None:
    assert normalize_signer("  Ma Chaîne LSF ") == "machaînelsf"
    assert split_for_signer("MaChaîneLSF") == split_for_signer("machaînelsf")


def test_split_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="empty"):
        split_for_signer("   ")


def test_assign_splits_covers_every_signer_once() -> None:
    assignment = assign_splits(SIGNERS)
    assert len(assignment) == len(SIGNERS)
    assert set(assignment.values()) <= set(SPLITS)


def test_twenty_synthetic_signers_meet_minimum_counts() -> None:
    assignment = assign_splits(SIGNERS)
    validate_split_counts(assignment)
    counts = {split: sum(1 for value in assignment.values() if value == split) for split in SPLITS}
    assert counts["train"] >= MIN_TRAIN_SIGNERS
    assert counts["validation"] + counts["test"] >= MIN_HELD_OUT_SIGNERS


def test_validate_split_counts_rejects_too_few_train_signers() -> None:
    assignment = {f"s{index}": "train" for index in range(MIN_TRAIN_SIGNERS - 1)}
    assignment["extra-validation"] = "validation"
    assignment["extra-test"] = "test"
    with pytest.raises(ValueError, match="train signers"):
        validate_split_counts(assignment)


def test_validate_split_counts_rejects_too_few_held_out_signers() -> None:
    assignment = {f"s{index}": "train" for index in range(MIN_TRAIN_SIGNERS)}
    with pytest.raises(ValueError, match="held-out"):
        validate_split_counts(assignment)


def test_validate_split_counts_rejects_unknown_split() -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        validate_split_counts({"a": "train", "b": "sideways"})


def test_video_integrity_accepts_consistent_rows() -> None:
    assignment = assign_splits(SIGNERS)
    rows = [
        {"video_id": f"video-{index}", "signer": signer}
        for index, signer in enumerate(SIGNERS)
        for _ in range(3)
    ]
    check_video_integrity(rows)
    assert set(assignment) >= {row["signer"] for row in rows}


def test_video_integrity_rejects_a_video_in_two_splits() -> None:
    signer_a = next(name for name in SIGNERS if split_for_signer(name) == "train")
    signer_b = next(name for name in SIGNERS if split_for_signer(name) != "train")
    rows = [
        {"video_id": "shared-video", "signer": signer_a},
        {"video_id": "shared-video", "signer": signer_b},
    ]
    with pytest.raises(ValueError, match="shared-video"):
        check_video_integrity(rows)
