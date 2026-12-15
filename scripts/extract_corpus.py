#!/usr/bin/env python3
"""Extract hand landmarks from manually downloaded videos into the dataset cache.

User-run step (needs the ``extract`` extra: mediapipe + opencv). Vincent
downloads the videos by hand (browser) and drops them in ``data/videos/``,
named ``<video_id>.mp4`` — the video_id is the YouTube id from
``data/urls.txt``. For each video, this script runs the MediaPipe Hand
Landmarker (Tasks API, hands only), writes ``data/landmarks/*.npz`` and the
``data/manifest.csv``. Frames rejected by the quality audit (no hand, low
confidence) are counted in ``data/audit.csv``.

Inputs:
- ``data/videos/<video_id>.mp4`` — the manually downloaded videos;
- ``data/labels.csv`` — ``video_id,letter,channel`` (letter A-Z, or the
  special label ``ALPHABET`` = one person signing A to Z in order, segmented
  into 26 letter clips automatically; ``channel`` = signer name for splits);
- ``data/urls.txt`` — source URLs, used only to fill ``source_url``.

Usage::

    uv run --locked --extra extract python scripts/extract_corpus.py

The split is NOT stored: it is recomputed from the signer (channel) by the
frozen rule in ``signpy.bench.splits``.
"""

import csv
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

from signpy.bench.dataset import MANIFEST_COLUMNS, write_manifest
from signpy.bench.extract import extract_video_file
from signpy.bench.segment import ALPHABET_LABEL, segment_alphabet_video
from signpy.bench.splits import normalize_signer

DATA = Path("data")
VIDEOS = DATA / "videos"


def video_id_from_url(url: str) -> str:
    """Return the YouTube video id of a watch/shorts URL."""
    match = re.search(r"(?:watch\?v=|shorts/)([\w-]{11})", url)
    if not match:
        msg = f"Cannot extract a video id from {url!r}."
        raise ValueError(msg)
    return match.group(1)


def load_urls(path: Path) -> dict[str, str]:
    """Return ``video_id -> url`` from the urls.txt reference list."""
    urls: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        url = line.split("#", 1)[0].strip()
        if url.startswith("http"):
            try:
                urls[video_id_from_url(url)] = url
            except ValueError:
                continue  # channel/playlist URLs have no video id
    return urls


def load_labels(path: Path) -> dict[str, tuple[str, str]]:
    """Return ``video_id -> (letter, channel)``.

    The special letter ``ALPHABET`` means the video shows one person signing
    A to Z in order: it is segmented into 26 letter clips automatically.
    """
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            row["video_id"]: (row["letter"].strip().upper(), row["channel"].strip())
            for row in csv.DictReader(stream)
        }


def _nfc(text: str) -> str:
    """Normalize Unicode to NFC so combining cedillas match precomposed ones."""
    return unicodedata.normalize("NFC", text)


def load_file_mapping(path: Path) -> dict[str, str]:
    """Return ``NFC(filename) -> video_id`` from ``data/files.csv`` (manual downloads).

    Falls back to the file stem when no mapping file exists.
    """
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as stream:
        return {_nfc(row["file"]): row["video_id"] for row in csv.DictReader(stream)}


def main() -> int:
    """Extract every labeled video found in data/videos and write manifest + audit."""
    labels = load_labels(DATA / "labels.csv")
    urls = load_urls(DATA / "urls.txt") if (DATA / "urls.txt").exists() else {}
    landmarks = DATA / "landmarks"
    landmarks.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    audit_path = DATA / "audit.csv"
    with audit_path.open("w", newline="", encoding="utf-8") as audit_stream:
        audit = csv.writer(audit_stream)
        audit.writerow(["video_id", "n_frames", "n_no_hand", "n_low_confidence", "rejection_rate"])
        video_files = sorted(VIDEOS.glob("*.mp4")) if VIDEOS.exists() else []
        if not video_files:
            print(f"no .mp4 files in {VIDEOS}/ — drop the downloaded videos there first")
            return 1
        file_map = load_file_mapping(DATA / "files.csv")
        for video_file in video_files:
            video_id = file_map.get(_nfc(video_file.name), video_file.stem)
            if video_id not in labels:
                print(f"skipped: {video_file.name} (no row in data/labels.csv)")
                continue
            letter, channel = labels[video_id]
            result = extract_video_file(video_file)
            audit.writerow(
                [
                    video_id,
                    result.n_frames,
                    result.n_no_hand,
                    result.n_low_confidence,
                    f"{result.rejection_rate:.3f}",
                ]
            )
            signer = normalize_signer(channel)
            source_url = urls.get(video_id, "")
            if letter == ALPHABET_LABEL:
                segmentation = segment_alphabet_video(result.frames)
                if not segmentation.motion_aligned:
                    print(
                        f"warning: {video_id} segmented uniformly (no motion alignment) "
                        "— spot-check the 26 segments by eye"
                    )
                for seg_letter, segment in segmentation.segments:
                    seg_id = f"{video_id}-{seg_letter}"
                    np.savez(landmarks / f"{seg_id}.npz", frames=segment.astype(np.float32))
                    rows.append(
                        {
                            "video_id": seg_id,
                            "signer": signer,
                            "source_url": source_url,
                            "letter": seg_letter,
                            "landmarks_path": f"landmarks/{seg_id}.npz",
                        }
                    )
                aligned = "motion-aligned" if segmentation.motion_aligned else "uniform"
                print(
                    f"extracted: {video_id} -> 26 segments A-Z "
                    f"({result.n_frames} frames, {aligned})"
                )
                continue
            np.savez(landmarks / f"{video_id}.npz", frames=result.frames.astype(np.float32))
            rows.append(
                {
                    "video_id": video_id,
                    "signer": signer,
                    "source_url": source_url,
                    "letter": letter,
                    "landmarks_path": f"landmarks/{video_id}.npz",
                }
            )
            print(f"extracted: {video_id} ({letter}, {result.n_frames} frames)")
    write_manifest(rows, DATA / "manifest.csv")
    print(f"manifest written: {len(rows)} rows (columns: {', '.join(MANIFEST_COLUMNS)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
