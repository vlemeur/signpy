"""Freeze signer-level data splits before any data collection.

The split of a signer is a pure function of ``sha256`` of the normalized
signer name, so it is fixed before collection and independent of any
performance metric (anti-cherry-picking). Frames of one video are never
split across sets: a video belongs to exactly one signer, and a signer to
exactly one split.
"""

import hashlib
from collections.abc import Iterable, Mapping

SPLIT_TRAIN = "train"
SPLIT_VALIDATION = "validation"
SPLIT_TEST = "test"
SPLITS = (SPLIT_TRAIN, SPLIT_VALIDATION, SPLIT_TEST)

# Hash buckets: 70 % train, 15 % validation, 15 % test.
_TRAIN_LIMIT = 70
_HELD_OUT_LIMIT = 85

MIN_TRAIN_SIGNERS = 12
MIN_HELD_OUT_SIGNERS = 3


def normalize_signer(name: str) -> str:
    """Return the canonical signer key: lowercase, whitespace removed."""
    return "".join(name.split()).lower()


def split_for_signer(name: str) -> str:
    """Return the frozen split of a signer from ``sha256`` of its name.

    The first 8 hex digits of the digest are read as an integer modulo 100:
    0-69 train, 70-84 validation, 85-99 test. The mapping is deterministic
    and was committed before any collection.
    """
    normalized = normalize_signer(name)
    if not normalized:
        msg = "Signer name must not be empty."
        raise ValueError(msg)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < _TRAIN_LIMIT:
        return SPLIT_TRAIN
    if bucket < _HELD_OUT_LIMIT:
        return SPLIT_VALIDATION
    return SPLIT_TEST


def assign_splits(signers: Iterable[str]) -> dict[str, str]:
    """Return the frozen ``{normalized_signer: split}`` assignment."""
    return {normalize_signer(name): split_for_signer(name) for name in signers}


def validate_split_counts(assignment: Mapping[str, str]) -> None:
    """Check the frozen assignment meets the minimum signer counts.

    Raises ``ValueError`` when fewer than ``MIN_TRAIN_SIGNERS`` signers are
    in train or fewer than ``MIN_HELD_OUT_SIGNERS`` in validation + test.
    More sources must then be collected; the rule itself never changes.
    """
    counts = {split: 0 for split in SPLITS}
    for split in assignment.values():
        if split not in counts:
            msg = f"Unknown split {split!r}."
            raise ValueError(msg)
        counts[split] += 1
    if counts[SPLIT_TRAIN] < MIN_TRAIN_SIGNERS:
        msg = f"Need at least {MIN_TRAIN_SIGNERS} train signers, got {counts[SPLIT_TRAIN]}."
        raise ValueError(msg)
    held_out = counts[SPLIT_VALIDATION] + counts[SPLIT_TEST]
    if held_out < MIN_HELD_OUT_SIGNERS:
        msg = f"Need at least {MIN_HELD_OUT_SIGNERS} held-out signers, got {held_out}."
        raise ValueError(msg)


def check_video_integrity(rows: Iterable[Mapping[str, str]]) -> None:
    """Check that no video and no signer spans several splits.

    Each row must expose ``video_id`` and ``signer``. Raises ``ValueError``
    if a video is assigned to more than one split or a signer to more than
    one split, which would leak frames of one video across sets.
    """
    video_splits: dict[str, str] = {}
    signer_splits: dict[str, str] = {}
    for row in rows:
        video_id = row["video_id"]
        signer = normalize_signer(row["signer"])
        split = split_for_signer(signer)
        if video_id in video_splits and video_splits[video_id] != split:
            msg = f"Video {video_id!r} appears in splits {video_splits[video_id]!r} and {split!r}."
            raise ValueError(msg)
        if signer in signer_splits and signer_splits[signer] != split:
            msg = f"Signer {signer!r} appears in two splits."
            raise ValueError(msg)
        video_splits[video_id] = split
        signer_splits[signer] = split
