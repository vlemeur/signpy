#!/usr/bin/env python3
"""Re-segment ALPHABET videos with the improved motion-peak boundaries.

Reads ``data/manifest.csv``, rebuilds each video's detected frame sequence
by concatenating its letter segments in A-Z order, re-segments with
``signpy.bench.segment.segment_alphabet_video`` and rewrites the per-letter
``.npz`` files and the manifest. Run after extraction, no network needed::

    uv run --locked python scripts/resegment.py
"""

import sys
from pathlib import Path

import numpy as np

from signpy.bench.dataset import LETTERS, load_manifest, write_manifest
from signpy.bench.segment import segment_alphabet_video

DATA = Path("data")


def main() -> int:
    """Re-segment every video that has 26 letter rows in the manifest."""
    rows = load_manifest(DATA / "manifest.csv")
    by_video: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        base = row["video_id"].rsplit("-", 1)[0]
        by_video.setdefault(base, {})[row["letter"]] = row
    new_rows: list[dict[str, str]] = []
    for base, letters in sorted(by_video.items()):
        if sorted(letters) != list(LETTERS):
            print(f"skipped {base}: {len(letters)} letters, not a full alphabet video")
            new_rows.extend(letters.values())
            continue
        full = np.concatenate(
            [np.load(DATA / letters[letter]["landmarks_path"])["frames"] for letter in LETTERS]
        )
        result = segment_alphabet_video(full)
        aligned = "motion-aligned" if result.motion_aligned else "UNIFORM (spot-check!)"
        for letter, segment in result.segments:
            seg_id = f"{base}-{letter}"
            np.savez(DATA / "landmarks" / f"{seg_id}.npz", frames=segment.astype(np.float32))
            new_rows.append(
                {
                    "video_id": seg_id,
                    "signer": letters[letter]["signer"],
                    "source_url": letters[letter]["source_url"],
                    "letter": letter,
                    "landmarks_path": f"landmarks/{seg_id}.npz",
                }
            )
        print(f"{base}: re-segmented ({len(full)} frames, {aligned})")
    write_manifest(new_rows, DATA / "manifest.csv")
    print(f"manifest rewritten: {len(new_rows)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
