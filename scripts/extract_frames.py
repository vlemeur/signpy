#!/usr/bin/env python3
"""Dump one image every STEP seconds of a video, named ``<id>_<start>_<end>.jpg``.

For visual inspection and manual data entry: browse ``data/frames/<video_id>/``
in a file manager (sort by name) and note the letter shown in each window.

User-run::

    uv run --locked python scripts/extract_frames.py f4lNBEPd_gA
    uv run --locked python scripts/extract_frames.py f4lNBEPd_gA --step 0.5

Volume warning: a 130 s video at step 0.1 produces ~1300 images (~100 MB).
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2 as _cv2
from common import VIDEOS, _nfc, load_file_mapping

# cv2 is a compiled module whose members are invisible to ty; use it untyped.
cv2: Any = _cv2

DATA = Path("data")
FRAMES = DATA / "frames"
MAX_WIDTH = 640


def dump_frames(video_file: Path, video_id: str, step: float) -> int:
    """Write one JPEG per ``step``-second window; return the number written."""
    out_dir = FRAMES / video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_file))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(fps * step))
    written = 0
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride == 0:
            start = index / fps
            end = start + step
            if frame.shape[1] > MAX_WIDTH:
                height = round(frame.shape[0] * MAX_WIDTH / frame.shape[1])
                frame = cv2.resize(frame, (MAX_WIDTH, height), interpolation=cv2.INTER_AREA)
            name = f"{video_id}_{start:.1f}_{end:.1f}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            written += 1
        index += 1
    capture.release()
    return written


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_id", help="YouTube video id (see data/files.csv)")
    parser.add_argument("--step", type=float, default=0.1, help="seconds between images")
    args = parser.parse_args(argv[1:])

    file_map = load_file_mapping(DATA / "files.csv")
    id_to_file = {video_id: name for name, video_id in file_map.items()}
    if args.video_id not in id_to_file:
        msg = f"Unknown video_id {args.video_id!r}; known: {sorted(id_to_file)}"
        raise SystemExit(msg)
    video_file = VIDEOS / id_to_file[args.video_id]
    # files.csv keys are NFC-normalized; find the actual on-disk name
    on_disk = next(p for p in VIDEOS.glob("*.mp4") if _nfc(p.name) == _nfc(video_file.name))
    n = dump_frames(on_disk, args.video_id, args.step)
    print(f"{n} images in {FRAMES / args.video_id}/ (step {args.step}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
