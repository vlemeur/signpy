"""Load the extracted-landmarks dataset manifest.

The manifest is a CSV kept in the local, non-committed ``data/`` cache. Each
row is one video: signer, source URL, letter and the extracted landmarks
file. The split is never read from the manifest: it is recomputed from the
signer with the frozen rule in ``signpy.bench.splits``.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from signpy.bench.splits import SPLITS, normalize_signer, split_for_signer
from signpy.landmarks.scoring import normalize_frames, normalize_hand_plain

LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CLASSES = len(LETTERS)
LETTER_TO_INDEX = {letter: index for index, letter in enumerate(LETTERS)}

MANIFEST_COLUMNS = ("video_id", "signer", "source_url", "letter", "landmarks_path")


@dataclass
class Sample:
    """One labeled video: raw landmarks of its frames and its frozen split."""

    video_id: str
    signer: str
    source_url: str
    letter: str
    split: str
    frames: np.ndarray  # raw (n_frames, 21, 3) landmarks, one hand per frame

    @property
    def label(self) -> int:
        """Return the class index of the letter."""
        return LETTER_TO_INDEX[self.letter]

    def normalized(self) -> np.ndarray:
        """Return the normalized frames, shape ``(n_frames, 21, 3)``."""
        return normalize_frames([frame for frame in self.frames])

    def plain(self) -> np.ndarray:
        """Return wrist-relative scale-normalized frames (benchmark features)."""
        return np.array([normalize_hand_plain(frame) for frame in self.frames])


def letter_is_valid(letter: str) -> bool:
    """Return True when ``letter`` is a single uppercase LSF alphabet letter."""
    return letter in LETTER_TO_INDEX


def write_manifest(rows: list[dict[str, str]], path: Path) -> None:
    """Write the manifest CSV with a fixed column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def load_manifest(path: Path) -> list[dict[str, str]]:
    """Read the manifest CSV and validate every row."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            msg = f"Unexpected manifest columns: {reader.fieldnames}."
            raise ValueError(msg)
        rows = list(reader)
    for row in rows:
        if not letter_is_valid(row["letter"]):
            msg = f"Invalid letter {row['letter']!r} for video {row['video_id']!r}."
            raise ValueError(msg)
        if split_for_signer(row["signer"]) not in SPLITS:
            msg = f"Invalid signer {row['signer']!r}."
            raise ValueError(msg)
    return rows


def load_sample(row: dict[str, str], root: Path) -> Sample:
    """Load one video's landmarks and attach its frozen split."""
    signer = normalize_signer(row["signer"])
    archive = np.load(root / row["landmarks_path"])
    frames = np.asarray(archive["frames"], dtype=float)
    if frames.ndim != 3 or frames.shape[1:] != (21, 3):
        msg = f"Landmarks of {row['video_id']!r} have shape {frames.shape}, expected (n, 21, 3)."
        raise ValueError(msg)
    return Sample(
        video_id=row["video_id"],
        signer=signer,
        source_url=row["source_url"],
        letter=row["letter"],
        split=split_for_signer(signer),
        frames=frames,
    )


def load_dataset(manifest_path: Path, root: Path) -> list[Sample]:
    """Load every sample of the manifest, sorted by video id."""
    samples = [load_sample(row, root) for row in load_manifest(manifest_path)]
    return sorted(samples, key=lambda sample: sample.video_id)


def split_samples(samples: list[Sample], split: str) -> list[Sample]:
    """Return the samples of one split, keeping the manifest order."""
    if split not in SPLITS:
        msg = f"Unknown split {split!r}."
        raise ValueError(msg)
    return [sample for sample in samples if sample.split == split]
