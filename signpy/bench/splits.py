"""Freeze signer-level dataset splits with a deterministic hash rule.

The split of a signer is a pure function of ``sha256`` of its normalized
name, fixed before any model is trained: it never depends on a performance
metric (anti-cherry-picking). Each video belongs to exactly one signer, so
frames of one video never leak across splits. Adding a new signer never
changes the split of an existing one.

Thresholds are frozen: changing them after the first scoring run would be
cherry-picking. If a split lacks signers, more sources must be collected,
never move the thresholds.
"""

import hashlib
from collections.abc import Iterable, Mapping

SPLIT_TRAIN = "train"
SPLIT_VALIDATION = "validation"
SPLIT_TEST = "test"
SPLITS = (SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST)

# Bucket thresholds, frozen before the first training run: 75 % train,
# 10 % validation, 15 % test. On the 19 collected signers this yields
# 13 train / 3 validation / 3 test (see tests/test_splits.py).
TRAIN_LIMIT = 75
VALIDATION_LIMIT = 85

MIN_TRAIN_SIGNERS = 12
MIN_VALIDATION_SIGNERS = 3
MIN_TEST_SIGNERS = 3


def normalize_signer(name: str) -> str:
    """Return the canonical signer key: lowercase, whitespace removed."""
    return "".join(name.split()).lower()


def signer_bucket(name: str) -> int:
    """Return the frozen bucket of a signer, an integer in ``[0, 100)``."""
    normalized = normalize_signer(name)
    if not normalized:
        msg = "Signer name must not be empty."
        raise ValueError(msg)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def split_for_signer(name: str) -> str:
    """Return the frozen split of a signer."""
    bucket = signer_bucket(name)
    if bucket < TRAIN_LIMIT:
        return SPLIT_TRAIN
    if bucket < VALIDATION_LIMIT:
        return SPLIT_VALIDATION
    return SPLIT_TEST


def assign_splits(signers: Iterable[str]) -> dict[str, str]:
    """Return the frozen ``{normalized_signer: split}`` assignment."""
    return {normalize_signer(name): split_for_signer(name) for name in signers}


def validate_split_counts(assignment: Mapping[str, str]) -> None:
    """Check the frozen assignment meets the minimum signer counts.

    Raises ``ValueError`` when a split has fewer signers than its minimum:
    more sources must then be collected, the rule itself never changes.
    """
    counts = {split: 0 for split in SPLITS}
    for signer, split in assignment.items():
        if split not in counts:
            msg = f"Unknown split {split!r} for signer {signer!r}."
            raise ValueError(msg)
        counts[split] += 1
    minimums = {
        SPLIT_TRAIN: MIN_TRAIN_SIGNERS,
        SPLIT_VALIDATION: MIN_VALIDATION_SIGNERS,
        SPLIT_TEST: MIN_TEST_SIGNERS,
    }
    for split, minimum in minimums.items():
        if counts[split] < minimum:
            msg = f"Need at least {minimum} {split} signers, got {counts[split]}."
            raise ValueError(msg)
