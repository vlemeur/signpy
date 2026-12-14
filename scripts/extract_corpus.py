#!/usr/bin/env python3
"""Extract hand landmarks from collected videos into the dataset cache.

User-run step (needs the ``collect`` extra: mediapipe + opencv), after
``scripts/collect.py``. For every video in ``data/sources.csv`` it runs the
MediaPipe Hand Landmarker (Tasks API, hands only), writes
``data/landmarks/<video_id>.npz`` and appends the video to
``data/manifest.csv`` with its letter label. Frames rejected by the
quality audit (no hand, low confidence) are counted in
``data/audit.csv``.

Usage::

    uv run --locked --extra collect python scripts/extract_corpus.py data/labels.csv

``data/labels.csv`` maps ``video_id,letter`` (A-Z). The split is NOT stored:
it is recomputed from the signer (channel) by the frozen rule in
``signpy.bench.splits``.
"""

import csv
import sys
from pathlib import Path

import numpy as np

from signpy.bench.dataset import MANIFEST_COLUMNS, write_manifest
from signpy.bench.extract import extract_video_file
from signpy.bench.splits import normalize_signer

DATA = Path("data")


def load_labels(path: Path) -> dict[str, str]:
    """Return the ``video_id -> letter`` labeling."""
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["video_id"]: row["letter"].strip().upper() for row in csv.DictReader(stream)}


def main() -> int:
    """Extract every labeled video and write manifest + audit."""
    labels = load_labels(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "labels.csv")
    sources = DATA / "sources.csv"
    with sources.open(newline="", encoding="utf-8") as stream:
        videos = {row["video_id"]: row for row in csv.DictReader(stream)}
    landmarks = DATA / "landmarks"
    landmarks.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    audit_path = DATA / "audit.csv"
    with audit_path.open("w", newline="", encoding="utf-8") as audit_stream:
        audit = csv.writer(audit_stream)
        audit.writerow(["video_id", "n_frames", "n_no_hand", "n_low_confidence", "rejection_rate"])
        for video_id, letter in labels.items():
            source = videos.get(video_id)
            if source is None:
                print(f"no source for {video_id}, skipped")
                continue
            result = extract_video_file(DATA / source["file"])
            np.savez(landmarks / f"{video_id}.npz", frames=result.frames.astype(np.float32))
            audit.writerow(
                [
                    video_id,
                    result.n_frames,
                    result.n_no_hand,
                    result.n_low_confidence,
                    f"{result.rejection_rate:.3f}",
                ]
            )
            rows.append(
                {
                    "video_id": video_id,
                    "signer": normalize_signer(source["channel"]),
                    "source_url": source["url"],
                    "letter": letter,
                    "landmarks_path": f"landmarks/{video_id}.npz",
                }
            )
            print(f"extracted: {video_id} ({letter}, {result.n_frames} frames)")
    write_manifest(rows, DATA / "manifest.csv")
    print(f"manifest written: {len(rows)} videos (columns: {', '.join(MANIFEST_COLUMNS)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
