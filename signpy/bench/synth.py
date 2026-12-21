"""Generate a synthetic corpus to smoke-test the benchmark pipeline offline.

The generated dataset mimics the real one: ``annotations.csv`` plus one
landmark ``.npz`` cache per letter clip, with synthetic signer names that
cover the frozen split minimums. Each letter has a distinct hand shape plus
small noise, shared across signers, so a nearest-prototype model should score
near-perfectly on every split: if it does not, the pipeline (not the data)
is broken.

This is a smoke test of the plumbing, **not** an evaluation result. Numbers
produced on synthetic data must never be reported as benchmark results.

Usage::

    uv run --locked python -m signpy.bench.synth /tmp/signpy-synth
    uv run --locked python -m signpy.bench --root /tmp/signpy-synth \
        --split validation --models chance prototype logreg
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from signpy.bench.dataset import LETTER_TO_INDEX, LETTERS, landmarks_name
from signpy.bench.splits import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VALIDATION, split_for_signer
from signpy.landmarks.scoring import HAND_LANDMARKS

SIGNERS_PER_SPLIT = {SPLIT_TRAIN: 12, SPLIT_VALIDATION: 3, SPLIT_TEST: 3}


def synthetic_signers() -> dict[str, list[str]]:
    """Return synthetic signer names covering the frozen split minimums."""
    by_split = {split: [] for split in SIGNERS_PER_SPLIT}
    for index in range(1000):
        name = f"synth{index:03d}"
        split = split_for_signer(name)
        if len(by_split[split]) < SIGNERS_PER_SPLIT[split]:
            by_split[split].append(name)
        if all(len(by_split[split]) >= SIGNERS_PER_SPLIT[split] for split in SIGNERS_PER_SPLIT):
            break
    return by_split


def letter_frames(label: int, seed: int, n_frames: int = 8, noise: float = 0.05) -> np.ndarray:
    """Return one letter clip's frames: a distinct hand shape per letter + noise."""
    base = np.random.default_rng(1000 + label).normal(size=(HAND_LANDMARKS, 3))
    base[0] = (0.0, 0.0, 0.0)
    base[9] = (0.0, -1.0, 0.0)
    rng = np.random.default_rng(seed)
    return np.stack(
        [base + rng.normal(scale=noise, size=(HAND_LANDMARKS, 3)) for _ in range(n_frames)]
    )


def write_synthetic_dataset(
    root: Path, letters: str = "".join(LETTERS), n_frames: int = 8
) -> dict[str, list[str]]:
    """Write a synthetic dataset (``annotations.csv`` + ``landmarks/``) under ``root``.

    Returns the ``{split: [signer, ...]}`` assignment. Every signer gets one
    clip per letter, with the same per-letter shape across signers plus noise,
    so the splits are separable and a prototype model should generalize.
    """
    landmarks = root / "landmarks"
    landmarks.mkdir(parents=True, exist_ok=True)
    signers = synthetic_signers()
    rows = []
    for split_signers in signers.values():
        for signer_index, signer in enumerate(split_signers):
            for letter in letters:
                label = LETTER_TO_INDEX[letter]
                frames = letter_frames(label, seed=label * 1000 + signer_index, n_frames=n_frames)
                np.savez(landmarks / landmarks_name(signer, letter), frames=frames)
                rows.append((signer, "Synthetic", letter, "1.0", "2.0"))
    with (root / "annotations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video_id", "title", "letter", "start_s", "end_s"])
        writer.writerows(rows)
    return signers


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: write a synthetic dataset under ``root``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="output directory (annotations.csv + landmarks/)")
    parser.add_argument("--frames", type=int, default=8, help="frames per letter clip")
    args = parser.parse_args(argv)
    signers = write_synthetic_dataset(args.root, n_frames=args.frames)
    counts = {split: len(names) for split, names in signers.items()}
    print(f"synthetic dataset written to {args.root} (signers: {counts})")
    print(
        "smoke test: uv run --locked python -m signpy.bench "
        f"--root {args.root} --split validation --models chance prototype logreg"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
