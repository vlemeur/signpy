#!/usr/bin/env python3
"""Relabel alphabet videos by per-frame nearest-reference voting.

The positional assumption "the video signs A to Z in order" does not hold for
every video. Instead, every stored frame is classified against the bundled LSF
reference images (``signpy/static/lsf_alphabet/*.jpg``, landmarks via the
MediaPipe Hand Landmarker in IMAGE mode), and each segment gets the majority
letter of its frames. A video signing the full alphabet once should relabel to
a permutation of A-Z — printed for eyeballing.

Inputs: ``data/manifest.csv`` + ``data/landmarks/*.npz`` (from extract_corpus).
Output: rewritten ``data/manifest.csv``. Run::

    uv run --locked --extra extract python scripts/relabel.py
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from signpy.bench.dataset import LETTERS, load_manifest, write_manifest
from signpy.bench.extract import _as_mp_image, _landmarks_of, ensure_model
from signpy.landmarks.scoring import normalize_hand

DATA = Path("data")
FRAME_STRIDE = 3  # classify every 3rd frame


def _image_landmarker(model_path: Path):
    from mediapipe.tasks import python as mp_python  # ty: ignore[import-not-found]
    from mediapipe.tasks.python import vision  # ty: ignore[import-not-found]

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
    return vision.HandLandmarker.create_from_options(options)


def reference_shapes(landmarker, static_dir: Path) -> dict[str, np.ndarray]:
    """Return normalized hand shape per letter from the reference images."""
    refs: dict[str, np.ndarray] = {}
    for letter in LETTERS:
        image = np.array(Image.open(static_dir / f"{letter}.jpg").convert("RGB"))
        hand = _landmarks_of(landmarker.detect(_as_mp_image(image)))
        if hand is not None:
            refs[letter] = normalize_hand(hand)
    return refs


def majority_letter(frames: np.ndarray, refs: dict[str, np.ndarray]) -> str:
    """Return the majority reference letter over the segment's sampled frames."""
    votes: dict[str, int] = {}
    for frame in frames[::FRAME_STRIDE]:
        normalized = normalize_hand(frame)
        best = min(refs, key=lambda lamb: float(np.linalg.norm(normalized - refs[lamb])))
        votes[best] = votes.get(best, 0) + 1
    if not votes:
        msg = "No frame could be classified."
        raise ValueError(msg)
    return max(votes, key=votes.get)


def main() -> int:
    """Rewrite the manifest letters by per-segment reference majority vote."""
    from signpy.app.paths import PATH_STATIC  # noqa: PLC0415

    landmarker = _image_landmarker(ensure_model())
    refs = reference_shapes(landmarker, PATH_STATIC / "lsf_alphabet")
    print(f"reference shapes: {len(refs)}/26 letters")
    rows = load_manifest(DATA / "manifest.csv")
    by_video: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_video.setdefault(row["video_id"].rsplit("-", 1)[0], []).append(row)
    for base, group in sorted(by_video.items()):
        labels = []
        for row in sorted(group, key=lambda r: LETTERS.index(r["letter"])):
            frames = np.load(DATA / row["landmarks_path"])["frames"]
            row["letter"] = majority_letter(frames, refs)
            labels.append(row["letter"])
        is_permutation = sorted(labels) == list(LETTERS)
        print(f"{base}: labels={'permutation A-Z OK' if is_permutation else labels}")
    write_manifest(rows, DATA / "manifest.csv")
    print(f"manifest rewritten: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
