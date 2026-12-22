"""Load the benchmark dataset: manual letter annotations + extracted landmarks.

Each sample is one letter clip of one video: the raw hand landmarks of its
frames, its label, and its frozen split (a pure function of the signer, see
``signpy.bench.splits``). One video is one signer, so the signer key is the
normalized ``video_id``.

Landmarks live in the local, non-committed ``data/`` cache, one file per
letter clip: ``<landmarks_dir>/<video_id>-<LETTER>.npz`` with a single
``frames`` array of shape ``(n_frames, 21, 3)`` (first detected hand per
frame). They are produced by ``scripts/extract_landmarks.py`` (user-run).
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from signpy.bench.splits import normalize_signer, split_for_signer
from signpy.landmarks.scoring import (
    HAND_LANDMARKS,
    MIDDLE_MCP,
    WRIST,
    normalize_hand_plain,
)

LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CLASSES = len(LETTERS)
LETTER_TO_INDEX = {letter: index for index, letter in enumerate(LETTERS)}


@dataclass
class Sample:
    """One labeled letter clip: raw landmarks of its frames and frozen split."""

    video_id: str
    signer: str
    letter: str
    frames: np.ndarray  # raw (n_frames, 21, 3) landmarks, first hand per frame
    split: str

    @property
    def label(self) -> int:
        """Return the class index of the letter."""
        return LETTER_TO_INDEX[self.letter]

    def plain(self) -> np.ndarray:
        """Return wrist-relative, scale-normalized frames, shape ``(n, 21, 3)``."""
        return np.array([normalize_hand_plain(frame) for frame in self.frames])

    def plain_motion(self) -> np.ndarray:
        """Return normalized hand shapes plus the 2D wrist trajectory.

        The result has shape ``(n, 65)``: the 63 features of ``plain()`` and
        the wrist XY position relative to the clip mean, divided by the median
        hand scale of the clip. Unlike ``plain()``, this preserves global hand
        motion while remaining invariant to camera translation and distance.
        """
        return motion_features(self.frames)


def mirror_sample(sample: Sample) -> Sample:
    """Return the horizontally mirrored twin of ``sample``.

    The twin flips x like a mirrored video would (``x -> 1 - x`` in normalized
    image coordinates), keeping the same label, signer and split: a mirrored
    letter is still the same letter, signed by the other hand. Mirrored twins
    therefore stay in the same cross-validation fold as their original.
    """
    frames = sample.frames.copy()
    frames[:, :, 0] = 1.0 - frames[:, :, 0]
    return Sample(
        video_id=sample.video_id,
        signer=sample.signer,
        letter=sample.letter,
        frames=frames,
        split=sample.split,
    )


def mirror_augment(samples: list[Sample]) -> list[Sample]:
    """Return ``samples`` plus their mirrored twins: both chiralities per clip.

    Data augmentation against chirality shortcuts: the model sees every letter
    of every signer as left- and right-handed, instead of relying on the
    dataset's chirality majority. Originals come first, twins second.
    """
    return list(samples) + [mirror_sample(sample) for sample in samples]


def motion_features(frames: np.ndarray) -> np.ndarray:
    """Return plain hand shapes plus the 2D wrist trajectory, shape ``(n, 65)``.

    ``frames`` are raw ``(n, 21, 3)`` landmarks. This is the feature computation
    of ``gru_motion``, shared by training (:meth:`Sample.plain_motion`) and
    inference (the app predictor), so both see identical inputs.
    """
    if len(frames) == 0:
        msg = "Cannot compute motion features on an empty sequence."
        raise ValueError(msg)
    plain = np.array([normalize_hand_plain(frame) for frame in frames])
    plain = plain.reshape(len(frames), HAND_LANDMARKS * 3)
    wrist = frames[:, WRIST, :2]
    scales = np.linalg.norm(
        frames[:, MIDDLE_MCP, :] - frames[:, WRIST, :],
        axis=1,
    )
    scale = float(np.median(scales))
    if scale < 1e-6:
        msg = "Hand scale is too small: the wrist and middle-MCP landmarks overlap."
        raise ValueError(msg)
    trajectory = (wrist - wrist.mean(axis=0)) / scale
    return np.concatenate([plain, trajectory], axis=1)


def model_features(sample: Sample, model: str | None = None) -> np.ndarray:
    """Return the features expected by ``model`` for one sample."""
    if model == "gru_motion":
        return sample.plain_motion()
    return sample.plain()


def letter_is_valid(letter: str) -> bool:
    """Return True when ``letter`` is a single uppercase alphabet letter."""
    return letter in LETTER_TO_INDEX


def landmarks_name(video_id: str, letter: str) -> str:
    """Return the cache filename of one letter clip's landmarks."""
    return f"{video_id}-{letter}.npz"


def load_annotations(path: Path) -> list[tuple[str, str]]:
    """Return ``[(video_id, letter), ...]`` from ``data/annotations.csv``.

    Rows with an empty timestamp are ignored (annotation in progress).
    """
    pairs = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if not row["start_s"].strip() or not row["end_s"].strip():
                continue
            letter = row["letter"].strip().upper()
            if not letter_is_valid(letter):
                msg = f"Invalid letter {letter!r} in {path}."
                raise ValueError(msg)
            pairs.append((row["video_id"].strip(), letter))
    return pairs


def load_sample(video_id: str, letter: str, landmarks_dir: Path) -> Sample:
    """Load one letter clip's landmarks and attach its frozen split."""
    path = landmarks_dir / landmarks_name(video_id, letter)
    if not path.exists():
        msg = (
            f"Missing landmarks for {video_id}-{letter}: {path}. "
            "Run scripts/extract_landmarks.py first (user-run)."
        )
        raise FileNotFoundError(msg)
    archive = np.load(path)
    frames = np.asarray(archive["frames"], dtype=float)
    if frames.ndim != 3 or frames.shape[1:] != (HAND_LANDMARKS, 3):
        msg = (
            f"Landmarks of {video_id}-{letter} have shape {frames.shape}, "
            f"expected (n, {HAND_LANDMARKS}, 3)."
        )
        raise ValueError(msg)
    signer = normalize_signer(video_id)
    return Sample(
        video_id=video_id,
        signer=signer,
        letter=letter,
        frames=frames,
        split=split_for_signer(signer),
    )


def load_dataset(annotations_path: Path, landmarks_dir: Path) -> list[Sample]:
    """Load every annotated sample, sorted by video id then letter.

    Raises ``ValueError`` listing any clip whose landmark file contains zero
    frames: such a clip cannot be scored (a majority vote on an empty sequence
    is undefined), and silently dropping it would bias the evaluation. Fix the
    annotation or document the exclusion, then re-extract the clip.
    """
    samples = [
        load_sample(video_id, letter, landmarks_dir)
        for video_id, letter in load_annotations(annotations_path)
    ]
    empty = [f"{sample.video_id}-{sample.letter}" for sample in samples if len(sample.frames) == 0]
    if empty:
        msg = (
            "Clips with zero detected frames — check the annotation or the video "
            "quality, then re-extract: " + ", ".join(empty)
        )
        raise ValueError(msg)
    return sorted(samples, key=lambda sample: (sample.video_id, sample.letter))


def split_samples(samples: list[Sample], split: str) -> list[Sample]:
    """Return the samples of one split, keeping the dataset order."""
    return [sample for sample in samples if sample.split == split]
