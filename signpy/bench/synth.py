"""Generate a synthetic fingerspelling corpus for offline pipeline tests.

The synthetic corpus mimics the real manifest layout (``manifest.csv`` +
``landmarks/*.npz`` under a root directory) so the whole bench pipeline can
run without any download. It is never used as an evaluation result: reports
produced from it are labeled SYNTHETIC.
"""

from pathlib import Path

import numpy as np

from signpy.bench.dataset import LETTERS, MANIFEST_COLUMNS, write_manifest
from signpy.landmarks.scoring import HAND_LANDMARKS

DYNAMIC_LETTERS = ("J", "Z")


def letter_prototypes(seed: int = 0) -> dict[str, np.ndarray]:
    """Return one fixed random hand shape per letter."""
    rng = np.random.default_rng(seed)
    prototypes = {}
    for letter in LETTERS:
        hand = rng.normal(size=(HAND_LANDMARKS, 3)) * 0.4
        hand[0] = (0.0, 0.0, 0.0)
        hand[9] = (0.0, -1.0, 0.0)
        prototypes[letter] = hand
    return prototypes


def make_synthetic_corpus(
    root: Path,
    n_signers: int = 20,
    videos_per_signer: int = 2,
    min_frames: int = 10,
    max_frames: int = 20,
    seed: int = 0,
) -> Path:
    """Write a synthetic corpus under ``root`` and return the manifest path.

    Each signer gets ``videos_per_signer`` videos, one letter per video,
    cycling through the alphabet. Letters J and Z get a linear drift across
    frames so temporal models have something to learn.
    """
    root = Path(root)
    landmarks_dir = root / "landmarks"
    landmarks_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    prototypes = letter_prototypes(seed=seed)
    rows: list[dict[str, str]] = []
    for signer_index in range(n_signers):
        signer = f"signer-{signer_index + 1:02d}"
        style = rng.normal(size=(HAND_LANDMARKS, 3)) * 0.05
        for video_index in range(videos_per_signer):
            letter = LETTERS[(signer_index + video_index) % len(LETTERS)]
            video_id = f"{signer}-video-{video_index}"
            n_frames = int(rng.integers(min_frames, max_frames + 1))
            frames = (
                prototypes[letter] + style + rng.normal(size=(n_frames, HAND_LANDMARKS, 3)) * 0.02
            )
            if letter in DYNAMIC_LETTERS:
                drift = np.linspace(0.0, 0.4, n_frames)[:, None, None] * np.array([1.0, 1.0, 0.0])
                frames = frames + drift
            landmarks_path = f"landmarks/{video_id}.npz"
            np.savez(landmarks_dir / f"{video_id}.npz", frames=frames.astype(np.float32))
            rows.append(
                {
                    "video_id": video_id,
                    "signer": signer,
                    "source_url": f"synthetic://{signer}/{video_id}",
                    "letter": letter,
                    "landmarks_path": landmarks_path,
                }
            )
    manifest_path = root / "manifest.csv"
    write_manifest(rows, manifest_path)
    return manifest_path


__all__ = ["MANIFEST_COLUMNS", "make_synthetic_corpus", "letter_prototypes"]
