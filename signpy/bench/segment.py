"""Split a video of the LSF alphabet signed in order into one segment per letter.

Videos where a person signs A to Z in order (the common format of public
LSF alphabet videos) need no per-letter manual labeling. Two strategies:

- **motion-aligned**: held letters produce low hand motion, transitions
  between letters produce motion peaks. When exactly ``n_letters - 1``
  clear peaks are found, they become the segment boundaries — this absorbs
  spoken/signed intros and outros;
- **uniform fallback**: otherwise the video is cut into ``n_letters`` equal
  contiguous segments and the result is flagged for human spot-checking.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from signpy.bench.dataset import LETTERS

ALPHABET_LABEL = "ALPHABET"
SMOOTHING_WINDOW = 5


def motion_envelope(frames: np.ndarray) -> np.ndarray:
    """Return the per-frame mean landmark displacement from the previous frame."""
    if len(frames) < 2:
        return np.zeros(len(frames))
    displacement = np.linalg.norm(np.diff(frames, axis=0), axis=2).mean(axis=1)
    return np.concatenate([np.zeros(1), displacement])


def _smooth(values: np.ndarray, window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """Moving-average smoothing, edge-preserving enough for peak picking."""
    if window <= 1 or len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="same")


def find_letter_boundaries(frames: np.ndarray, n_letters: int) -> np.ndarray | None:
    """Return segment boundaries from the ``n_letters - 1`` strongest motion peaks.

    Real alphabet videos produce more than ``n_letters - 1`` local maxima
    above ``mean + std`` (J/Z move, signing flows), so instead of requiring an
    exact count, the strongest peaks are picked greedily with a minimum
    separation of half a segment. Returns None when fewer than
    ``n_letters - 1`` peaks exist (caller falls back to uniform split).
    """
    motion = _smooth(motion_envelope(frames))
    if len(motion) < 3:
        return None
    threshold = float(np.mean(motion) + np.std(motion))
    candidates = [
        index
        for index in range(1, len(motion) - 1)
        if motion[index] >= motion[index - 1]
        and motion[index] > motion[index + 1]
        and motion[index] > threshold
    ]
    min_separation = max(1, len(frames) // (n_letters * 3))
    chosen: list[int] = []
    for index in sorted(candidates, key=lambda i: -motion[i]):
        if all(abs(index - other) >= min_separation for other in chosen):
            chosen.append(index)
        if len(chosen) == n_letters - 1:
            break
    if len(chosen) < n_letters - 1:
        return None
    boundaries = np.array([0, *sorted(chosen), len(frames)])
    if np.any(np.diff(boundaries) < 1):
        return None
    return boundaries


@dataclass
class Segmentation:
    """Letter segments of one video, and whether motion alignment succeeded."""

    segments: list[tuple[str, np.ndarray]]
    motion_aligned: bool


def segment_alphabet_video(frames: np.ndarray, letters: Sequence[str] = LETTERS) -> Segmentation:
    """Segment a video signed A to Z in order into ``[(letter, frames), ...]``.

    ``frames`` has shape ``(n_frames, 21, 3)``. Raises ``ValueError`` when
    there are fewer frames than letters.
    """
    if frames.ndim != 3:
        msg = f"Expected frames of shape (n, 21, 3), got {frames.shape}."
        raise ValueError(msg)
    n_frames = len(frames)
    if n_frames < len(letters):
        msg = f"Need at least {len(letters)} frames to segment one letter each, got {n_frames}."
        raise ValueError(msg)
    boundaries = find_letter_boundaries(frames, len(letters))
    motion_aligned = boundaries is not None
    if boundaries is None:
        boundaries = np.linspace(0, n_frames, len(letters) + 1).round().astype(int)
    segments = [
        (letter, frames[boundaries[index] : boundaries[index + 1]])
        for index, letter in enumerate(letters)
    ]
    return Segmentation(segments=segments, motion_aligned=motion_aligned)
