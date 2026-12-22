"""Tests for benchmark dataset loading (annotations + landmark caches)."""

import csv

import numpy as np
import pytest

from signpy.bench.dataset import (
    LETTER_TO_INDEX,
    NUM_CLASSES,
    Sample,
    landmarks_name,
    load_annotations,
    load_dataset,
    load_sample,
    mirror_augment,
    mirror_sample,
    split_samples,
)
from signpy.bench.splits import SPLIT_TRAIN, split_for_signer
from signpy.landmarks.scoring import (
    HAND_LANDMARKS,
    MIDDLE_MCP,
    WRIST,
    normalize_hand_plain,
)


def _fake_hand(seed: int = 0) -> np.ndarray:
    """Build a plausible hand shape of 21 landmarks."""
    rng = np.random.default_rng(seed)
    hand = rng.normal(size=(HAND_LANDMARKS, 3))
    hand[0] = (0.0, 0.0, 0.0)
    hand[9] = (0.0, -1.0, 0.0)
    return hand


def _write_landmarks(directory, video_id: str, letter: str, frames: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / landmarks_name(video_id, letter), frames=frames)


def _write_annotations(path, rows: list[tuple[str, str, str, str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video_id", "title", "letter", "start_s", "end_s"])
        writer.writerows(rows)


def test_letters_cover_the_alphabet() -> None:
    assert NUM_CLASSES == 26
    assert LETTER_TO_INDEX["A"] == 0
    assert LETTER_TO_INDEX["Z"] == 25


def test_load_annotations_skips_unfinished_rows(tmp_path) -> None:
    path = tmp_path / "annotations.csv"
    _write_annotations(
        path,
        [
            ("vid1", "Title", "A", "1.0", "2.0"),
            ("vid1", "Title", "B", "", ""),  # annotation in progress
            ("vid2", "Title", "c", "3.0", "4.0"),  # lowercase accepted
        ],
    )
    assert load_annotations(path) == [("vid1", "A"), ("vid2", "C")]


def test_load_annotations_rejects_invalid_letters(tmp_path) -> None:
    path = tmp_path / "annotations.csv"
    _write_annotations(path, [("vid1", "Title", "1", "1.0", "2.0")])
    with pytest.raises(ValueError, match="Invalid letter"):
        load_annotations(path)


def test_load_sample_attaches_label_and_frozen_split(tmp_path) -> None:
    frames = np.stack([_fake_hand(seed) for seed in range(4)])
    _write_landmarks(tmp_path, "QrOdNX32HyA", "A", frames)
    sample = load_sample("QrOdNX32HyA", "A", tmp_path)
    assert sample.label == LETTER_TO_INDEX["A"]
    assert sample.signer == "qrodnx32hya"
    assert sample.split == split_for_signer("QrOdNX32HyA") == SPLIT_TRAIN
    np.testing.assert_allclose(sample.frames, frames)


def test_load_sample_reports_missing_landmarks(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing landmarks"):
        load_sample("QrOdNX32HyA", "A", tmp_path)


def test_load_sample_rejects_bad_shapes(tmp_path) -> None:
    _write_landmarks(tmp_path, "QrOdNX32HyA", "A", np.zeros((4, 5, 3)))
    with pytest.raises(ValueError, match="expected"):
        load_sample("QrOdNX32HyA", "A", tmp_path)


def test_sample_plain_normalizes_every_frame() -> None:
    frames = np.stack([_fake_hand(seed) for seed in range(3)])
    sample = Sample(
        video_id="vid",
        signer="vid",
        letter="B",
        frames=frames,
        split=SPLIT_TRAIN,
    )
    plain = sample.plain()
    assert plain.shape == (3, HAND_LANDMARKS, 3)
    np.testing.assert_allclose(plain[0], normalize_hand_plain(frames[0]))
    # Translation and scale invariance of the benchmark features.
    moved = Sample(
        video_id="vid",
        signer="vid",
        letter="B",
        frames=frames * 2.5 + np.array([3.0, -2.0, 0.5]),
        split=SPLIT_TRAIN,
    )
    np.testing.assert_allclose(moved.plain(), plain, rtol=1e-5, atol=1e-5)


def test_sample_plain_motion_preserves_wrist_trajectory() -> None:
    hand = _fake_hand(0)
    offsets = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [3.0, 2.0, 0.0]])
    frames = np.stack([hand + offset for offset in offsets])
    sample = Sample(
        video_id="vid",
        signer="vid",
        letter="J",
        frames=frames,
        split=SPLIT_TRAIN,
    )
    features = sample.plain_motion()
    assert features.shape == (4, HAND_LANDMARKS * 3 + 2)
    np.testing.assert_allclose(features[:, :63], sample.plain().reshape(4, 63))
    scale = np.linalg.norm(hand[MIDDLE_MCP] - hand[WRIST])
    expected_trajectory = (offsets[:, :2] - offsets[:, :2].mean(axis=0)) / scale
    np.testing.assert_allclose(features[:, 63:], expected_trajectory)

    # The static clip has exactly the same per-frame normalized hand shapes,
    # but no wrist trajectory: motion features must distinguish the two.
    static = Sample(
        video_id="vid",
        signer="vid",
        letter="J",
        frames=np.stack([hand for _ in offsets]),
        split=SPLIT_TRAIN,
    )
    np.testing.assert_allclose(static.plain(), sample.plain())
    np.testing.assert_allclose(static.plain_motion()[:, 63:], 0.0, atol=1e-7)
    assert not np.allclose(static.plain_motion()[:, 63:], features[:, 63:])

    moved = Sample(
        video_id="vid",
        signer="vid",
        letter="J",
        frames=frames * 2.5 + np.array([3.0, -2.0, 0.5]),
        split=SPLIT_TRAIN,
    )
    np.testing.assert_allclose(moved.plain_motion(), features, rtol=1e-5, atol=1e-5)


def test_load_dataset_reads_every_annotated_clip(tmp_path) -> None:
    annotations = tmp_path / "annotations.csv"
    landmarks = tmp_path / "landmarks"
    _write_annotations(
        annotations,
        [
            ("QrOdNX32HyA", "Title", "A", "1.0", "2.0"),
            ("QrOdNX32HyA", "Title", "B", "2.0", "3.0"),
            ("ZJ76KuoAiKg", "Title", "A", "1.0", "2.0"),
        ],
    )
    for video_id, letter in (("QrOdNX32HyA", "A"), ("QrOdNX32HyA", "B"), ("ZJ76KuoAiKg", "A")):
        _write_landmarks(landmarks, video_id, letter, np.stack([_fake_hand(0)]))
    samples = load_dataset(annotations, landmarks)
    assert [(s.video_id, s.letter) for s in samples] == [
        ("QrOdNX32HyA", "A"),
        ("QrOdNX32HyA", "B"),
        ("ZJ76KuoAiKg", "A"),
    ]


def test_load_dataset_rejects_clips_with_zero_frames(tmp_path) -> None:
    annotations = tmp_path / "annotations.csv"
    landmarks = tmp_path / "landmarks"
    _write_annotations(annotations, [("QrOdNX32HyA", "Title", "A", "1.0", "2.0")])
    _write_landmarks(landmarks, "QrOdNX32HyA", "A", np.zeros((0, HAND_LANDMARKS, 3)))
    with pytest.raises(ValueError, match="zero detected frames"):
        load_dataset(annotations, landmarks)


def test_split_samples_filters_by_frozen_split(tmp_path) -> None:
    annotations = tmp_path / "annotations.csv"
    landmarks = tmp_path / "landmarks"
    # QrOdNX32HyA is train, 07J8hKW8oj4 is test (frozen buckets).
    _write_annotations(
        annotations,
        [
            ("QrOdNX32HyA", "Title", "A", "1.0", "2.0"),
            ("07J8hKW8oj4", "Title", "A", "1.0", "2.0"),
        ],
    )
    for video_id in ("QrOdNX32HyA", "07J8hKW8oj4"):
        _write_landmarks(landmarks, video_id, "A", np.stack([_fake_hand(0)]))
    samples = load_dataset(annotations, landmarks)
    train = split_samples(samples, SPLIT_TRAIN)
    test = split_samples(samples, "test")
    assert [s.video_id for s in train] == ["QrOdNX32HyA"]
    assert [s.video_id for s in test] == ["07J8hKW8oj4"]


def _sample(signer: str = "alice", letter: str = "B") -> Sample:
    return Sample(
        video_id="vid",
        signer=signer,
        letter=letter,
        frames=np.stack([_fake_hand(0), _fake_hand(1)]),
        split=SPLIT_TRAIN,
    )


def test_mirror_sample_flips_x_and_keeps_identity() -> None:
    sample = _sample()
    original_frames = sample.frames.copy()
    twin = mirror_sample(sample)
    assert twin.video_id == sample.video_id
    assert twin.signer == sample.signer
    assert twin.letter == sample.letter
    assert twin.split == sample.split
    assert twin.label == sample.label
    np.testing.assert_allclose(twin.frames[:, :, 0], 1.0 - original_frames[:, :, 0])
    np.testing.assert_allclose(twin.frames[:, :, 1:], original_frames[:, :, 1:])
    # The original sample is not mutated.
    np.testing.assert_allclose(sample.frames, original_frames)


def test_mirror_sample_plain_features_are_x_negated() -> None:
    sample = _sample()
    twin = mirror_sample(sample)
    np.testing.assert_allclose(twin.plain()[:, :, 0], -sample.plain()[:, :, 0])
    np.testing.assert_allclose(twin.plain()[:, :, 1:], sample.plain()[:, :, 1:])


def test_mirror_augment_doubles_every_clip_with_its_twin() -> None:
    samples = [_sample(signer="alice"), _sample(signer="bob")]
    augmented = mirror_augment(samples)
    assert len(augmented) == 2 * len(samples)
    # Originals come first, unchanged (same objects).
    assert all(original is twin for original, twin in zip(augmented, samples, strict=False))
    twins = augmented[len(samples) :]
    assert [twin.signer for twin in twins] == ["alice", "bob"]
    for original, twin in zip(samples, twins, strict=True):
        assert twin.letter == original.letter
        np.testing.assert_allclose(twin.frames[:, :, 0], 1.0 - original.frames[:, :, 0])
