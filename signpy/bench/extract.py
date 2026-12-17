"""Extract hand landmarks from videos with the MediaPipe Tasks API.

Only the Hand Landmarker is used (``mediapipe.tasks.vision.HandLandmarker``),
never the legacy ``mp.solutions.hands`` API, and only hands are extracted: no
face, no body, no image is kept — just 21 landmark coordinates per frame.

``mediapipe`` and ``cv2`` are imported lazily inside the functions that need
them, so importing this module (and running the test suite) works without
them. Collection is a user-run step: install the ``extract`` extra and
call :func:`extract_video_file`.
"""

import os
import shutil
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from signpy.landmarks.scoring import HAND_LANDMARKS

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("data") / "hand_landmarker.task"
MIN_MODEL_SIZE = 1_000_000
MIN_HAND_SCORE = 0.5


def ensure_model(path: str | Path | None = None) -> Path:
    """Return the local path of the hand landmarker model, downloading it once.

    ``path`` defaults to ``$MP_MODEL_PATH`` or ``data/hand_landmarker.task``;
    the download URL can be overridden with ``$MP_MODEL_URL``. A file larger
    than ``MIN_MODEL_SIZE`` is assumed valid and not re-downloaded.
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


class _Landmarker(Protocol):
    def detect_for_video(self, image: Any, timestamp_ms: int) -> Any: ...

    def detect(self, image: Any) -> Any: ...


@dataclass
class ExtractionResult:
    """Landmarks of one video plus the quality audit counters."""

    frames: np.ndarray  # (n_detected, 21, 3) float, first hand of each frame
    frame_indexes: np.ndarray  # index of each kept frame in the video
    n_no_hand: int = 0
    n_low_confidence: int = field(default=0)

    @property
    def n_frames(self) -> int:
        """Return the number of frames kept."""
        return len(self.frames)

    @property
    def n_video_frames(self) -> int:
        """Return the total number of frames in the source video (kept + rejected)."""
        return len(self.frames) + self.n_no_hand + self.n_low_confidence

    @property
    def rejection_rate(self) -> float:
        """Return the share of frames rejected by the audit."""
        total = len(self.frames) + self.n_no_hand + self.n_low_confidence
        return 0.0 if total == 0 else (self.n_no_hand + self.n_low_confidence) / total


def _fail_fast_telemetry() -> None:
    """Point HTTP(S) at a dead local port so MediaPipe clearcut telemetry fails instantly.

    The telemetry upload otherwise hangs on the network (observed: extraction
    process stuck at 0% CPU for hours). Only called once the landmarker
    model is cached locally, so the first-run model download still has a
    working network. ``setdefault`` lets the user override the proxy.
    """
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.setdefault(var, "http://127.0.0.1:9")


def make_hand_landmarker(model_path: str | Path | None = None) -> _Landmarker:
    """Create a Hand Landmarker from the Tasks API.

    Without ``model_path``, the model is downloaded once to
    ``data/hand_landmarker.task`` via :func:`ensure_model`. ``mediapipe`` is
    imported here so the rest of the package stays usable without the
    ``extract`` extra installed.
    """
    from mediapipe.tasks import python as mp_python  # ty: ignore[import-not-found]
    from mediapipe.tasks.python import vision  # ty: ignore[import-not-found]

    if model_path is None:
        model_path = ensure_model()
    else:
        ensure_model(model_path)
    _fail_fast_telemetry()
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=MIN_HAND_SCORE,
    )
    return vision.HandLandmarker.create_from_options(options)


def _landmarks_of(result: Any) -> np.ndarray | None:
    """Return the first hand's 21 landmarks of a detection result, or None."""
    hands = getattr(result, "hand_landmarks", None) or []
    if not hands:
        return None
    first = hands[0]
    try:
        count = len(first)
    except TypeError:
        return None
    if count != HAND_LANDMARKS:
        return None
    return np.array([[p.x, p.y, p.z] for p in first], dtype=float)


def _hand_score(result: Any) -> float:
    """Return the detection score of the first hand, 0 when absent."""
    scores = getattr(result, "handedness", None) or []
    if not scores:
        return 0.0
    return float(scores[0][0].score)


def extract_frames(
    frames: list[np.ndarray], landmarker: _Landmarker, fps: float = 30.0
) -> ExtractionResult:
    """Run the landmarker on RGB frames and audit the detections.

    Frames without a hand or with a hand score below ``MIN_HAND_SCORE``
    (low light, extreme angles) are rejected and counted, never silently
    dropped.
    """
    kept: list[np.ndarray] = []
    indexes: list[int] = []
    n_no_hand = 0
    n_low_confidence = 0
    for index, frame in enumerate(frames):
        result = landmarker.detect_for_video(_as_mp_image(frame), int(index * 1000.0 / fps))
        landmarks = _landmarks_of(result)
        if landmarks is None:
            n_no_hand += 1
            continue
        if _hand_score(result) < MIN_HAND_SCORE:
            n_low_confidence += 1
            continue
        kept.append(landmarks)
        indexes.append(index)
    frames_array = (
        np.array(kept, dtype=float) if kept else np.empty((0, HAND_LANDMARKS, 3), dtype=float)
    )
    return ExtractionResult(
        frames=frames_array,
        frame_indexes=np.array(indexes, dtype=int),
        n_no_hand=n_no_hand,
        n_low_confidence=n_low_confidence,
    )


def _as_mp_image(frame: np.ndarray) -> Any:
    """Wrap an RGB uint8 frame as a MediaPipe Image when mediapipe is present.

    Without mediapipe (offline tests with a fake landmarker) the raw frame is
    passed through unchanged.
    """
    try:
        import mediapipe as mp  # ty: ignore[import-not-found]
    except ImportError:
        return frame
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)


MAX_FRAME_WIDTH = 640


def read_video_frames(
    video_path: str | Path, max_frames: int | None = None, max_width: int = MAX_FRAME_WIDTH
) -> list[np.ndarray]:
    """Decode a video file into RGB uint8 frames (``cv2`` imported lazily).

    Frames wider than ``max_width`` are downscaled: hand-landmark detection
    does not need full HD, and CPU inference is much faster on smaller
    frames.
    """
    import cv2  # ty: ignore[import-not-found]

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        msg = f"Cannot open video {video_path}."
        raise ValueError(msg)
    frames: list[np.ndarray] = []
    while max_frames is None or len(frames) < max_frames:
        ok, bgr = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] > max_width:
            height = round(rgb.shape[0] * max_width / rgb.shape[1])
            rgb = cv2.resize(rgb, (max_width, height), interpolation=cv2.INTER_AREA)
        frames.append(rgb)
    capture.release()
    return frames


def extract_video_file(
    video_path: str | Path,
    model_path: str | Path | None = None,
    max_frames: int | None = None,
    fps: float = 30.0,
) -> ExtractionResult:
    """Extract the landmarks of one video file end to end."""
    landmarker = make_hand_landmarker(model_path)
    frames = read_video_frames(video_path, max_frames=max_frames)
    return extract_frames(frames, landmarker, fps=fps)
