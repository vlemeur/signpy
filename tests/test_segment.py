"""Tests for the alphabet-in-order video segmentation."""

import numpy as np
import pytest

from signpy.bench.dataset import LETTERS
from signpy.bench.segment import (
    ALPHABET_LABEL,
    find_letter_boundaries,
    motion_envelope,
    segment_alphabet_video,
)


def _held_letter_frames(n_frames: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n_frames, 21, 3)) * 0.01


def _alphabet_video(hold: int = 10, transition: int = 4, n_letters: int = 26) -> np.ndarray:
    """Synthetic video: 26 held letters separated by short motion bursts."""
    parts = []
    rng = np.random.default_rng(0)
    base = rng.normal(size=(21, 3))
    for letter in range(n_letters):
        parts.append(base + rng.normal(size=(hold, 21, 3)) * 0.01 + letter)
        if letter < n_letters - 1:
            burst = base + rng.normal(size=(transition, 21, 3)) * 0.5 + letter
            parts.append(burst)
    return np.concatenate(parts)


def test_motion_envelope_is_zero_for_static_video() -> None:
    frames = np.zeros((10, 21, 3))
    np.testing.assert_array_equal(motion_envelope(frames), np.zeros(10))


def test_find_letter_boundaries_on_clean_alphabet_video() -> None:
    frames = _alphabet_video()
    boundaries = find_letter_boundaries(frames, 26)
    assert boundaries is not None
    assert len(boundaries) == 27
    assert boundaries[0] == 0 and boundaries[-1] == len(frames)


def test_segmentation_aligns_on_motion_peaks() -> None:
    frames = _alphabet_video()
    result = segment_alphabet_video(frames)
    assert result.motion_aligned
    assert [letter for letter, _ in result.segments] == list(LETTERS)
    assert sum(len(segment) for _, segment in result.segments) == len(frames)


def test_find_letter_boundaries_tolerates_extra_peaks() -> None:
    """A J/Z-like wiggle adds peaks: the 25 strongest must still be chosen."""
    frames = _alphabet_video()
    rng = np.random.default_rng(7)
    wiggle = rng.normal(size=(6, 21, 3)) * 0.8
    frames = np.concatenate([frames[:50], wiggle, frames[50:]])  # mid-hold wiggle, like J/Z
    boundaries = find_letter_boundaries(frames, 26)
    assert boundaries is not None
    assert len(boundaries) == 27
    assert np.all(np.diff(boundaries) >= 1)


def test_segmentation_falls_back_to_uniform_on_static_video() -> None:
    frames = np.tile(np.random.default_rng(1).normal(size=(1, 21, 3)), (260, 1, 1))
    result = segment_alphabet_video(frames)
    assert not result.motion_aligned
    sizes = [len(segment) for _, segment in result.segments]
    assert max(sizes) - min(sizes) <= 1
    assert sum(sizes) == 260


def test_uniform_segments_cover_all_frames_in_order() -> None:
    frames = np.arange(260 * 21 * 3).reshape(260, 21, 3)
    result = segment_alphabet_video(frames, letters=LETTERS[:4])
    segments = result.segments
    assert [letter for letter, _ in segments] == list(LETTERS[:4])
    np.testing.assert_array_equal(np.concatenate([seg for _, seg in segments]), frames)


def test_rejects_too_short_videos() -> None:
    with pytest.raises(ValueError, match="at least 26 frames"):
        segment_alphabet_video(np.zeros((10, 21, 3)))
    with pytest.raises(ValueError, match="shape"):
        segment_alphabet_video(np.zeros((10, 3)))


def test_alphabet_label_constant() -> None:
    assert ALPHABET_LABEL == "ALPHABET"
