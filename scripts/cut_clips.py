#!/usr/bin/env python3
"""Cut one mp4 per annotated letter chunk, for visual QA of the labeling.

For every fully annotated video in ``data/annotations.csv`` (or a single
``VIDEO_ID`` given as argument), writes ``data/clips/<video_id>-<LETTER>.mp4``
using the manual ``start_s``/``end_s`` timestamps. Cutting is done with
Re-encoded with libx264 (veryfast) so cuts are frame-accurate — ``-c copy``
would quantize to keyframes and clip the moving letters J/Z short.

User-run (needs ffmpeg on PATH)::

    python scripts/cut_clips.py            # all videos
    python scripts/cut_clips.py ZJ76KuoAiKg # one video
"""

import subprocess
import sys
from pathlib import Path

from common import (
    VIDEOS,
    _nfc,
    annotations_complete,
    load_annotations,
    load_file_mapping,
)

DATA = Path("data")
CLIPS = DATA / "clips"


def cut_video(video_file: Path, video_id: str, per_letter: dict[str, tuple[float, float]]) -> int:
    """Write one mp4 per letter of one video; return the number of clips written."""
    written = 0
    for letter, (start_s, end_s) in sorted(per_letter.items(), key=lambda item: item[1]):
        out = CLIPS / f"{video_id}-{letter}.mp4"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_s:.3f}",
            "-i",
            str(video_file),
            "-t",
            f"{end_s - start_s:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(out),
        ]
        subprocess.run(command, check=True)
        written += 1
    return written


def main(argv: list[str]) -> int:
    """Cut letter clips for all annotated videos (or one VIDEO_ID)."""
    only = argv[1] if len(argv) > 1 else None
    annotations = load_annotations(DATA / "annotations.csv")
    file_map = load_file_mapping(DATA / "files.csv")
    CLIPS.mkdir(parents=True, exist_ok=True)
    total = 0
    for video_file in sorted(VIDEOS.glob("*.mp4")):
        video_id = file_map.get(_nfc(video_file.name), video_file.stem)
        if only and video_id != only:
            continue
        per_letter = annotations.get(video_id, {})
        if not annotations_complete(per_letter):
            print(f"skipped: {video_file.name} (annotations.csv incomplete for {video_id})")
            continue
        n = cut_video(video_file, video_id, per_letter)
        total += n
        print(f"cut: {video_id} -> {n} clips in {CLIPS}/")
    print(f"done: {total} clips in {CLIPS}/ — play them to check the labeling")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
