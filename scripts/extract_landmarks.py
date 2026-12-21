#!/usr/bin/env python3
"""Extract hand landmarks for every annotated letter clip (user-run).

Reads ``data/annotations.csv``, reuses ``data/clips/<video_id>-<LETTER>.mp4``
when present (see ``scripts/cut_clips.py``) and otherwise cuts the segment on
the fly with ffmpeg, then runs the MediaPipe Hand Landmarker over each clip
and writes ``data/landmarks/<video_id>-<LETTER>.npz``. Existing landmark
files are not recomputed (delete them to force re-extraction).

Requires ffmpeg on PATH and downloads the MediaPipe model on first use::

    uv run --locked python scripts/extract_landmarks.py
    uv run --locked python scripts/extract_landmarks.py ZJ76KuoAiKg
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from common import VIDEOS, _nfc, annotations_complete, load_annotations, load_file_mapping

from signpy.bench.dataset import landmarks_name
from signpy.bench.extract import extract_clip, save_result

DATA = Path("data")
CLIPS = DATA / "clips"
LANDMARKS = DATA / "landmarks"


def ensure_clip(
    video_file: Path,
    video_id: str,
    letter: str,
    start_s: float,
    end_s: float,
    work_dir: Path,
) -> Path:
    """Return the clip path, cutting it into ``work_dir`` when not already cached.

    Cutting re-encodes with libx264 (veryfast) so cuts are frame-accurate,
    like ``scripts/cut_clips.py`` — ``-c copy`` would clip moving letters short.
    """
    cached = CLIPS / f"{video_id}-{letter}.mp4"
    if cached.exists():
        return cached
    out = work_dir / f"{video_id}-{letter}.mp4"
    subprocess.run(
        [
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
        ],
        check=True,
    )
    return out


def main(argv: list[str]) -> int:
    """Extract landmarks for all annotated videos (or one VIDEO_ID)."""
    only = argv[1] if len(argv) > 1 else None
    annotations = load_annotations(DATA / "annotations.csv")
    file_map = load_file_mapping(DATA / "files.csv")
    LANDMARKS.mkdir(parents=True, exist_ok=True)
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        for video_file in sorted(VIDEOS.glob("*.mp4")):
            video_id = file_map.get(_nfc(video_file.name), video_file.stem)
            if only and video_id != only:
                continue
            per_letter = annotations.get(video_id, {})
            if not annotations_complete(per_letter):
                print(f"skipped: {video_file.name} (annotations.csv incomplete for {video_id})")
                continue
            for letter, (start_s, end_s) in sorted(per_letter.items()):
                target = LANDMARKS / landmarks_name(video_id, letter)
                if target.exists():
                    continue
                clip = ensure_clip(video_file, video_id, letter, start_s, end_s, work_dir)
                # One fresh landmarker per clip: a VIDEO-mode landmarker models
                # one continuous stream and requires monotonically increasing
                # timestamps, so it must not be shared across clips.
                result = extract_clip(clip)
                save_result(result, target)
                total += 1
                print(
                    f"{video_id}-{letter}: {result.n_frames}/{result.n_video_frames} frames kept "
                    f"(no hand: {result.n_no_hand}, low confidence: {result.n_low_confidence})"
                )
    print(f"done: {total} landmark files in {LANDMARKS}/")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
