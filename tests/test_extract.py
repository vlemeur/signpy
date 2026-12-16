"""Tests for landmark extraction with a fake landmarker (offline)."""

from typing import Any

import numpy as np
import pytest

from signpy.bench.extract import (
    MIN_HAND_SCORE,
    MIN_MODEL_SIZE,
    ExtractionResult,
    _landmarks_of,
    ensure_model,
    extract_frames,
)
from signpy.landmarks.scoring import HAND_LANDMARKS


class _Point:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


class _Score:
    def __init__(self, score: float) -> None:
        self.score = score


class _Result:
    def __init__(self, hands: Any, score: float = 0.9) -> None:
        self.hand_landmarks = hands or []
        self.handedness = [[_Score(score)]] if hands else []


class _FakeLandmarker:
    """Return one scripted result per frame."""

    def __init__(self, results: list[_Result]) -> None:
        self._results = results
        self.calls = 0

    def detect_for_video(self, image, timestamp_ms: int):  # noqa: ANN001, ANN201
        result = self._results[self.calls]
        self.calls += 1
        return result

    def detect(self, image):  # noqa: ANN001, ANN201
        raise NotImplementedError


def _hand(seed: int) -> list[_Point]:
    rng = np.random.default_rng(seed)
    return [_Point(*point) for point in rng.normal(size=(HAND_LANDMARKS, 3))]


def _frames(count: int) -> list[np.ndarray]:
    return [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(count)]


def test_extract_frames_keeps_first_hand_of_each_frame() -> None:
    results = [_Result([_hand(1)]), _Result([_hand(2), _hand(3)])]
    outcome = extract_frames(_frames(2), _FakeLandmarker(results))
    assert outcome.frames.shape == (2, HAND_LANDMARKS, 3)
    assert outcome.frame_indexes.tolist() == [0, 1]
    assert outcome.n_no_hand == 0
    np.testing.assert_allclose(outcome.frames[0], [[p.x, p.y, p.z] for p in _hand(1)])


def test_extract_frames_counts_missing_hands() -> None:
    results = [_Result(None), _Result([_hand(1)]), _Result([])]
    outcome = extract_frames(_frames(3), _FakeLandmarker(results))
    assert outcome.frames.shape == (1, HAND_LANDMARKS, 3)
    assert outcome.frame_indexes.tolist() == [1]
    assert outcome.n_no_hand == 2


def test_extract_frames_rejects_low_confidence_hands() -> None:
    results = [_Result([_hand(1)], score=MIN_HAND_SCORE - 0.01), _Result([_hand(2)])]
    outcome = extract_frames(_frames(2), _FakeLandmarker(results))
    assert outcome.frame_indexes.tolist() == [1]
    assert outcome.n_low_confidence == 1


def test_extract_frames_with_no_detection_at_all() -> None:
    outcome = extract_frames(_frames(3), _FakeLandmarker([_Result(None)] * 3))
    assert outcome.frames.shape == (0, HAND_LANDMARKS, 3)
    assert outcome.n_frames == 0
    assert outcome.rejection_rate == 1.0


def test_landmarks_of_rejects_wrong_landmark_count() -> None:
    assert _landmarks_of(_Result([_Point(0.0, 0.0, 0.0)] * 5)) is None
    assert _landmarks_of(_Result(None)) is None


def test_rejection_rate_of_a_clean_video() -> None:
    outcome = ExtractionResult(
        frames=np.zeros((10, HAND_LANDMARKS, 3)),
        frame_indexes=np.arange(10),
    )
    assert outcome.rejection_rate == 0.0


def test_ensure_model_keeps_valid_existing_file(tmp_path, monkeypatch) -> None:
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"x" * (MIN_MODEL_SIZE + 1))
    monkeypatch.setenv("MP_MODEL_PATH", str(model))
    monkeypatch.setenv("MP_MODEL_URL", "file:///nonexistent")
    assert ensure_model() == model


def test_ensure_model_rejects_a_too_small_download(tmp_path, monkeypatch) -> None:
    source = tmp_path / "small.task"
    source.write_bytes(b"tiny")
    target = tmp_path / "out.task"
    monkeypatch.setenv("MP_MODEL_URL", source.as_uri())
    with pytest.raises(ValueError, match="too small"):
        ensure_model(target)
    assert not target.exists()


def test_extract_requires_a_real_video_file(tmp_path) -> None:
    pytest.importorskip("cv2")
    from signpy.bench.extract import read_video_frames

    with pytest.raises(ValueError, match="Cannot open video"):
        read_video_frames(tmp_path / "missing.mp4")


def test_fail_fast_telemetry_sets_dead_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from signpy.bench.extract import _fail_fast_telemetry

    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(var, raising=False)
    _fail_fast_telemetry()
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        assert os.environ[var] == "http://127.0.0.1:9"
