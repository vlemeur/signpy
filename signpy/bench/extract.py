"""Extract hand landmarks from letter clips with the MediaPipe Tasks API.

Only the Hand Landmarker is used (``mediapipe.tasks.vision.HandLandmarker``),
never the legacy ``mp.solutions.hands`` API, and only hands are extracted: no
face, no image is kept — just 21 landmark coordinates per frame.

Extraction is a user-run step: call ``scripts/extract_landmarks.py``. The
model weights are downloaded on first use by ``ensure_model``; tests inject a
fake landmarker and fake frame streams, so they stay offline.
"""

import os
import shutil
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2 as _cv2
import mediapipe as mp
import numpy as np

from signpy.landmarks.scoring import HAND_LANDMARKS

# cv2 is a compiled module whose members are invisible to ty; use it untyped.
cv2: Any = _cv2

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("data") / "hand_landmarker.task"
MIN_MODEL_SIZE = 1_000_000
# Upstream palm-detector threshold. 0.5 (the MediaPipe default) misses hands
# in some portrait / small-hand videos; 0.3 keeps those without degrading the
# clips that already worked. The downstream handedness filter stays stricter.
MIN_DETECTION_CONFIDENCE = 0.3
MIN_HAND_SCORE = 0.5


class _Landmarker(Protocol):
    """The subset of the Tasks API HandLandmarker used here."""

    def detect_for_video(self, image: Any, timestamp_ms: int) -> Any: ...

    def close(self) -> None: ...


@dataclass
class ExtractionResult:
    """Landmarks of one clip plus the quality audit counters."""

    frames: np.ndarray  # (n_detected, 21, 3) float, first hand of each kept frame
    frame_indexes: np.ndarray  # index of each kept frame in the source clip
    n_no_hand: int = 0
    n_low_confidence: int = 0

    @property
    def n_frames(self) -> int:
        """Return the number of frames kept."""
        return len(self.frames)

    @property
    def n_video_frames(self) -> int:
        """Return the total number of frames seen (kept + rejected)."""
        return len(self.frames) + self.n_no_hand + self.n_low_confidence


def ensure_model(path: str | Path | None = None) -> Path:
    """Return the local path of the hand landmarker model, downloading it once.

    ``path`` defaults to ``$MP_MODEL_PATH`` or ``data/hand_landmarker.task``;
    the download URL can be overridden with ``$MP_MODEL_URL``. A file larger
    than ``MIN_MODEL_SIZE`` is assumed valid and not re-downloaded. This is a
    user-run step: the agent never calls it.
    """
    target = Path(path) if path else Path(os.environ.get("MP_MODEL_PATH", DEFAULT_MODEL_PATH))
    if target.exists() and target.stat().st_size > MIN_MODEL_SIZE:
        return target
    url = os.environ.get("MP_MODEL_URL", DEFAULT_MODEL_URL)
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading MediaPipe hand landmarker model:\n  {url}\n  -> {target}")
    with urllib.request.urlopen(url) as response, target.open("wb") as out:
        shutil.copyfileobj(response, out)
    if target.stat().st_size <= MIN_MODEL_SIZE:
        target.unlink(missing_ok=True)
        msg = f"Downloaded model at {target} is too small — check MP_MODEL_URL."
        raise ValueError(msg)
    return target


def create_landmarker(model_path: str | Path | None = None) -> _Landmarker:
    """Create the Hand Landmarker in VIDEO mode."""
    path = ensure_model(model_path)
    # mp.tasks.vision is loaded dynamically by mediapipe and has no type stubs.
    tasks: Any = mp.tasks
    options = tasks.vision.HandLandmarkerOptions(
        base_options=tasks.BaseOptions(model_asset_path=str(path)),
        running_mode=tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
    )
    return tasks.vision.HandLandmarker.create_from_options(options)


def detect_frames(
    images: Iterable[tuple[int, float, Any]],
    landmarker: _Landmarker,
    min_score: float = MIN_HAND_SCORE,
) -> ExtractionResult:
    """Run ``landmarker.detect_for_video`` over ``(index, timestamp_ms, image)`` triples.

    Only the first detected hand is kept, when its handedness score reaches
    ``min_score``. Rejected frames are counted in the quality audit counters,
    never silently dropped.
    """
    kept: list[list[list[float]]] = []
    indexes: list[int] = []
    n_no_hand = 0
    n_low_confidence = 0
    for index, timestamp_ms, image in images:
        result = landmarker.detect_for_video(image, int(timestamp_ms))
        hands = result.hand_landmarks or []
        if not hands:
            n_no_hand += 1
            continue
        categories = (result.handedness or [[]])[0]
        score = categories[0].score if categories else 0.0
        if score < min_score:
            n_low_confidence += 1
            continue
        kept.append([[point.x, point.y, point.z] for point in hands[0]])
        indexes.append(index)
    frames = np.asarray(kept, dtype=float).reshape(-1, HAND_LANDMARKS, 3)
    return ExtractionResult(
        frames=frames,
        frame_indexes=np.asarray(indexes, dtype=int),
        n_no_hand=n_no_hand,
        n_low_confidence=n_low_confidence,
    )


def _iter_clip_images(clip_path: Path) -> Iterable[tuple[int, float, Any]]:
    """Yield ``(frame_index, timestamp_ms, mp_image)`` for each frame of a clip."""
    capture = cv2.VideoCapture(str(clip_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    index = 0
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            yield index, index * 1000.0 / fps, image
            index += 1
    finally:
        capture.release()


def extract_clip(
    clip_path: str | Path,
    landmarker: _Landmarker | None = None,
    model_path: str | Path | None = None,
) -> ExtractionResult:
    """Extract the first hand's landmarks of every frame of one clip.

    A VIDEO-mode landmarker expects monotonically increasing timestamps across
    all its calls: it models one continuous stream. Each clip is an independent
    stream, so when ``landmarker`` is None (the common case) this function
    creates a fresh landmarker — whose timestamps legitimately restart at
    zero — and closes it before returning. Pass an existing landmarker only if
    you manage that lifecycle yourself.

    Raises ``ValueError`` when no frame can be decoded at all (missing file,
    unreadable video): an empty result would otherwise look like a clip where
    no hand was ever detected.
    """
    owns_landmarker = landmarker is None
    if owns_landmarker:
        landmarker = create_landmarker(model_path)
    try:
        result = detect_frames(_iter_clip_images(Path(clip_path)), landmarker)
    finally:
        if owns_landmarker:
            landmarker.close()
    if result.n_video_frames == 0:
        msg = f"No frame decoded from {clip_path}: file missing or unreadable video."
        raise ValueError(msg)
    return result


def save_result(result: ExtractionResult, path: Path) -> None:
    """Write an extraction result as an ``.npz`` cache file.

    The ``frames`` array is what ``signpy.bench.dataset`` reads back; the
    indexes and audit counters stay in the file for quality reports.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        frames=result.frames,
        frame_indexes=result.frame_indexes,
        n_no_hand=result.n_no_hand,
        n_low_confidence=result.n_low_confidence,
    )
