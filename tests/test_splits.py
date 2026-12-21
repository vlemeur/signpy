"""Tests for the frozen signer-level split rule."""

import pytest

from signpy.bench.splits import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
    assign_splits,
    normalize_signer,
    signer_bucket,
    split_for_signer,
    validate_split_counts,
)

# The 19 collected signers (one per video) and their frozen buckets, computed
# with sha256 of the normalized video id. Frozen before the first training
# run: these values must never change, otherwise the protocol is broken.
FROZEN_BUCKETS = {
    "07J8hKW8oj4": (88, SPLIT_TEST),
    "7Q6vO50ryaU": (75, SPLIT_VALIDATION),
    "G_x6WX6kzD4": (77, SPLIT_VALIDATION),
    "HISRNuTnuWQ": (27, SPLIT_TRAIN),
    "H_DZk-fDDV8": (40, SPLIT_TRAIN),
    "LEGufnt4As8": (16, SPLIT_TRAIN),
    "OvE_pPXP8Us": (20, SPLIT_TRAIN),
    "QrOdNX32HyA": (57, SPLIT_TRAIN),
    "X7IwChDRG-4": (10, SPLIT_TRAIN),
    "XQEFR5YmIP4": (73, SPLIT_TRAIN),
    "YKDTxvfU_6E": (29, SPLIT_TRAIN),
    "Yz41S3J2MK8": (33, SPLIT_TRAIN),
    "ZJ76KuoAiKg": (48, SPLIT_TRAIN),
    "d3szrbozIXU": (96, SPLIT_TEST),
    "f4lNBEPd_gA": (65, SPLIT_TRAIN),
    "jg5zXcN2tlY": (86, SPLIT_TEST),
    "k9MYUafPt4s": (72, SPLIT_TRAIN),
    "sK3NyDGAO48": (75, SPLIT_VALIDATION),
    "ytC9vbwFiuE": (13, SPLIT_TRAIN),
}


def test_normalize_signer_lowercases_and_strips_whitespace() -> None:
    assert normalize_signer("  Jean Philippe ") == "jeanphilippe"
    assert normalize_signer("QrOdNX32HyA") == "qrodnx32hya"


def test_normalize_signer_rejects_empty_names() -> None:
    with pytest.raises(ValueError, match="empty"):
        signer_bucket("   ")


def test_split_is_deterministic_and_case_insensitive() -> None:
    assert split_for_signer("QrOdNX32HyA") == split_for_signer(" qrodnx32hya ")


def test_bucket_is_in_range() -> None:
    for name in ("a", "b", "c", "QrOdNX32HyA", "ZJ76KuoAiKg"):
        assert 0 <= signer_bucket(name) < 100


def test_frozen_buckets_on_collected_signers() -> None:
    for video_id, (bucket, split) in FROZEN_BUCKETS.items():
        assert signer_bucket(video_id) == bucket, video_id
        assert split_for_signer(video_id) == split, video_id


def test_frozen_split_counts_on_collected_signers() -> None:
    assignment = assign_splits(FROZEN_BUCKETS)
    counts = {split: 0 for split in (SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST)}
    for split in assignment.values():
        counts[split] += 1
    assert counts == {SPLIT_TRAIN: 13, SPLIT_VALIDATION: 3, SPLIT_TEST: 3}
    validate_split_counts(assignment)


def test_assign_splits_normalizes_signer_names() -> None:
    assignment = assign_splits([" QrOdNX32HyA "])
    assert assignment == {"qrodnx32hya": SPLIT_TRAIN}


def test_validate_split_counts_rejects_too_few_train_signers() -> None:
    assignment = {f"signer{i}": SPLIT_TRAIN for i in range(11)}
    assignment.update({f"val{i}": SPLIT_VALIDATION for i in range(3)})
    assignment.update({f"test{i}": SPLIT_TEST for i in range(3)})
    with pytest.raises(ValueError, match="train"):
        validate_split_counts(assignment)


def test_validate_split_counts_rejects_too_few_held_out_signers() -> None:
    assignment = {f"signer{i}": SPLIT_TRAIN for i in range(13)}
    assignment["onlyone"] = SPLIT_TEST
    with pytest.raises(ValueError, match="validation"):
        validate_split_counts(assignment)


def test_validate_split_counts_rejects_unknown_split() -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        validate_split_counts({"signer": "unknown"})
