"""Tests for landmark extraction (offline: fake landmarker, fake model download)."""

from pathlib import Path

import numpy as np
import pytest

from signpy.bench.dataset import load_sample
from signpy.bench.extract import (
    MIN_MODEL_SIZE,
    ExtractionResult,
    detect_frames,
    ensure_model,
    save_result,
)
from signpy.landmarks.scoring import HAND_LANDMARKS


class _FakePoint:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


class _FakeCategory:
    def __init__(self, score: float) -> None:
        self.score = score


class _FakeResult:
    def __init__(self, hands: list, scores: list[float]) -> None:
        self.hand_landmarks = hands
        self.handedness = [[_FakeCategory(score)] for score in scores]


def _fake_hand(seed: int = 0) -> list[_FakePoint]:
    rng = np.random.default_rng(seed)
    return [_FakePoint(*coords) for coords in rng.normal(size=(HAND_LANDMARKS, 3))]


class FakeLandmarker:
    """Images are ``(hands, scores)`` pairs; ``hands=None`` means no hand."""

    def detect_for_video(self, image, timestamp_ms: int) -> _FakeResult:
        hands, scores = image
        if hands is None:
            return _FakeResult([], [])
        return _FakeResult(hands, scores)

    def close(self) -> None:
        pass


def _stream(*frames) -> list[tuple[int, float, object]]:
    return [(index, index * 33.0, frame) for index, frame in enumerate(frames)]


def test_detect_frames_keeps_first_hand_and_indexes() -> None:
    hand = _fake_hand()
    result = detect_frames(_stream(([hand], [0.9]), ([hand], [0.8])), FakeLandmarker())
    assert result.n_frames == 2
    assert result.frames.shape == (2, HAND_LANDMARKS, 3)
    np.testing.assert_array_equal(result.frame_indexes, [0, 1])
    assert result.n_no_hand == 0
    assert result.n_low_confidence == 0
    np.testing.assert_allclose(result.frames[0, 0], [hand[0].x, hand[0].y, hand[0].z])


def test_detect_frames_counts_rejected_frames() -> None:
    hand = _fake_hand()
    result = detect_frames(
        _stream(
            ([hand], [0.9]),  # kept
            (None, []),  # no hand
            ([hand], [0.3]),  # below MIN_HAND_SCORE
            ([hand], [0.7]),  # kept
        ),
        FakeLandmarker(),
    )
    assert result.n_frames == 2
    assert result.n_no_hand == 1
    assert result.n_low_confidence == 1
    assert result.n_video_frames == 4
    np.testing.assert_array_equal(result.frame_indexes, [0, 3])


def test_detect_frames_without_handedness_scores_rejects() -> None:
    class NoScoreLandmarker:
        def detect_for_video(self, image, timestamp_ms: int) -> _FakeResult:
            result = _FakeResult([_fake_hand()], [0.9])
            result.handedness = []
            return result

        def close(self) -> None:
            pass

    result = detect_frames(_stream(("ignored", [])), NoScoreLandmarker())
    assert result.n_frames == 0
    assert result.n_low_confidence == 1


def test_detect_frames_on_empty_stream() -> None:
    result = detect_frames([], FakeLandmarker())
    assert result.n_frames == 0
    assert result.frames.shape == (0, HAND_LANDMARKS, 3)
    assert result.frame_indexes.shape == (0,)


def test_save_result_roundtrip_feeds_the_dataset(tmp_path) -> None:
    hand = _fake_hand()
    result = detect_frames(_stream(([hand], [0.9]), (None, [])), FakeLandmarker())
    path = tmp_path / "QrOdNX32HyA-A.npz"
    save_result(result, path)

    archive = np.load(path)
    assert archive["frames"].shape == (1, HAND_LANDMARKS, 3)
    assert int(archive["n_no_hand"]) == 1

    # The dataset reads the very same cache file back.
    sample = load_sample("QrOdNX32HyA", "A", tmp_path)
    np.testing.assert_allclose(sample.frames, result.frames)


def test_ensure_model_keeps_a_valid_local_file(tmp_path) -> None:
    path = tmp_path / "model.task"
    path.write_bytes(b"x" * (MIN_MODEL_SIZE + 1))
    assert ensure_model(path) == path  # no download attempted


def test_ensure_model_downloads_once(tmp_path, monkeypatch) -> None:
    path = tmp_path / "model.task"
    payload = b"x" * (MIN_MODEL_SIZE + 1)

    class _FakeResponse:
        def __init__(self) -> None:
            self._consumed = False

        def read(self, size: int = -1) -> bytes:
            if self._consumed:
                return b""
            self._consumed = True
            return payload

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("urllib.request.urlopen", lambda url: _FakeResponse())
    assert ensure_model(path) == path
    assert path.stat().st_size == len(payload)


def test_ensure_model_rejects_a_too_small_download(tmp_path, monkeypatch) -> None:
    path = tmp_path / "model.task"

    class _FakeResponse:
        def __init__(self) -> None:
            self._consumed = False

        def read(self, size: int = -1) -> bytes:
            if self._consumed:
                return b""
            self._consumed = True
            return b"tiny"

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("urllib.request.urlopen", lambda url: _FakeResponse())
    with pytest.raises(ValueError, match="too small"):
        ensure_model(path)
    assert not path.exists()


def test_extract_clip_rejects_an_unreadable_video(tmp_path) -> None:
    from signpy.bench.extract import extract_clip

    with pytest.raises(ValueError, match="No frame decoded"):
        extract_clip(tmp_path / "missing.mp4", landmarker=FakeLandmarker())


def test_extract_clip_closes_the_landmarker_it_creates(tmp_path, monkeypatch) -> None:
    """One fresh landmarker per clip: created and closed by extract_clip itself."""
    from signpy.bench.extract import extract_clip

    closed = []

    class _ClosableFake(FakeLandmarker):
        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(
        "signpy.bench.extract.create_landmarker", lambda *args, **kwargs: _ClosableFake()
    )
    monkeypatch.setattr(
        "signpy.bench.extract._iter_clip_images",
        lambda path: iter([(0, 0.0, ([_fake_hand()], [0.9]))]),
    )
    result = extract_clip(tmp_path / "clip.mp4")
    assert result.n_frames == 1
    assert closed == [True]


def test_extraction_result_counters() -> None:
    result = ExtractionResult(
        frames=np.zeros((3, HAND_LANDMARKS, 3)),
        frame_indexes=np.array([0, 1, 2]),
        n_no_hand=2,
        n_low_confidence=1,
    )
    assert result.n_frames == 3
    assert result.n_video_frames == 6


def test_default_model_path_is_local_cache() -> None:
    from signpy.bench.extract import DEFAULT_MODEL_PATH

    assert DEFAULT_MODEL_PATH == Path("data") / "hand_landmarker.task"
