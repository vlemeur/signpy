#!/usr/bin/env python3
"""Extract hand landmarks from manually downloaded videos into the dataset cache.

User-run step (needs the ``extract`` extra: mediapipe + opencv). Vincent
downloads the videos by hand (browser) and drops them in ``data/videos/``.
Every letter of every video is annotated by hand in ``data/annotations.csv``
(``video_id,letter,start_s,end_s``, seconds): this script cuts each video into
its 26 annotated letter clips, runs the MediaPipe Hand Landmarker (Tasks API,
hands only) on the frames, and writes ``data/landmarks/*.npz`` plus
``data/manifest.csv``. Frames rejected by the quality audit (no hand, low
confidence) are counted in ``data/audit.csv``. Videos whose annotations are
incomplete are skipped, so ``annotations.csv`` can be filled progressively.
Videos whose 26 chunk ``.npz`` files already exist are not re-extracted
(cache), so an interrupted run can simply be relaunched.

Inputs:
- ``data/videos/*.mp4`` — the manually downloaded videos;
- ``data/files.csv`` — ``file,video_id`` mapping of the downloaded filenames;
- ``data/annotations.csv`` — manual per-letter time intervals (seconds);
- ``data/labels.csv`` — ``video_id,channel`` (channel = signer name, used for splits);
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

from signpy.bench.dataset import LETTERS, MANIFEST_COLUMNS, letter_is_valid, write_manifest
from signpy.bench.extract import extract_video_file
from signpy.bench.splits import normalize_signer

DATA = Path("data")
VIDEOS = DATA / "videos"

# Bump when the chunking logic changes: cached .npz without this version are
# re-extracted automatically.
CHUNK_VERSION = 2


def _chunk_is_valid(path: Path) -> bool:
    """Return True when a cached chunk npz exists and matches CHUNK_VERSION."""
    if not path.exists():
        return False
    try:
        data = np.load(path)
        return "frames" in data and int(data["version"]) == CHUNK_VERSION
    except Exception:
        return False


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


def load_channels(path: Path) -> dict[str, str]:
    """Return ``video_id -> channel`` (signer name) from ``data/labels.csv``."""
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["video_id"]: row["channel"].strip() for row in csv.DictReader(stream)}


def load_annotations(path: Path) -> dict[str, dict[str, tuple[float, float]]]:
    """Return ``video_id -> {letter: (start_s, end_s)}`` from ``data/annotations.csv``.

    Rows with an empty timestamp are ignored (annotation in progress).
    """
    annotations: dict[str, dict[str, tuple[float, float]]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            start, end = row["start_s"].strip(), row["end_s"].strip()
            if not start or not end:
                continue
            letter = row["letter"].strip().upper()
            if not letter_is_valid(letter):
                msg = f"Invalid letter {letter!r} in {path}."
                raise ValueError(msg)
            annotations.setdefault(row["video_id"], {})[letter] = (float(start), float(end))
    return annotations


def annotations_complete(per_letter: dict[str, tuple[float, float]]) -> bool:
    """True when all 26 letters A-Z have valid, ordered, non-overlapping intervals."""
    if set(per_letter) != set(LETTERS):
        return False
    previous_end = 0.0
    for letter in LETTERS:
        start, end = per_letter[letter]
        if not 0 <= start < end or start < previous_end:
            return False
        previous_end = end
    return True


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


def video_fps(path: Path) -> float:
    """Return the frame rate of a video file (``cv2`` imported lazily)."""
    import cv2  # ty: ignore[import-not-found]

    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if not fps or fps <= 0:
        return 30.0
    return fps


def main() -> int:
    """Extract every fully annotated video found in data/videos; write manifest + audit."""
    channels = load_channels(DATA / "labels.csv")
    annotations = load_annotations(DATA / "annotations.csv")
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
        n_skipped = 0
        for video_file in video_files:
            video_id = file_map.get(_nfc(video_file.name), video_file.stem)
            if video_id not in channels:
                print(f"skipped: {video_file.name} (no row in data/labels.csv)")
                continue
            per_letter = annotations.get(video_id, {})
            if not annotations_complete(per_letter):
                n_skipped += 1
                print(f"skipped: {video_file.name} (annotations.csv incomplete for {video_id})")
                continue
            chunk_paths = {letter: landmarks / f"{video_id}-{letter}.npz" for letter in LETTERS}
            if all(_chunk_is_valid(path) for path in chunk_paths.values()):
                # Cache: all 26 chunks of this video were extracted by a previous
                # (possibly interrupted) run — reuse them, only rebuild the manifest.
                signer = normalize_signer(channels[video_id])
                source_url = urls.get(video_id, "")
                for letter in LETTERS:
                    seg_id = f"{video_id}-{letter}"
                    rows.append(
                        {
                            "video_id": seg_id,
                            "signer": signer,
                            "source_url": source_url,
                            "letter": letter,
                            "landmarks_path": f"landmarks/{seg_id}.npz",
                        }
                    )
                print(f"cached: {video_id} -> 26 segments A-Z (npz already present)")
                continue
            fps = video_fps(video_file)
            result = extract_video_file(video_file, fps=fps)
            audit.writerow(
                [
                    video_id,
                    result.n_frames,
                    result.n_no_hand,
                    result.n_low_confidence,
                    f"{result.rejection_rate:.3f}",
                ]
            )
            signer = normalize_signer(channels[video_id])
            source_url = urls.get(video_id, "")
            n_video_frames = result.n_video_frames
            kept_indexes = result.frame_indexes
            for letter in LETTERS:
                start_s, end_s = per_letter[letter]
                first = min(int(round(start_s * fps)), n_video_frames - 1)
                last = min(max(int(round(end_s * fps)), first + 1), n_video_frames)
                # result.frames is compressed (rejected frames removed): map the
                # annotated video-frame range onto kept positions via frame_indexes.
                pos_first = int(np.searchsorted(kept_indexes, first))
                pos_last = int(np.searchsorted(kept_indexes, last))
                segment = result.frames[pos_first:pos_last]
                seg_id = f"{video_id}-{letter}"
                if len(segment) == 0:
                    print(f"warning: {seg_id} empty (all frames rejected) — skipped")
                    continue
                np.savez(
                    chunk_paths[letter],
                    frames=segment.astype(np.float32),
                    version=CHUNK_VERSION,
                )
                rows.append(
                    {
                        "video_id": seg_id,
                        "signer": signer,
                        "source_url": source_url,
                        "letter": letter,
                        "landmarks_path": f"landmarks/{seg_id}.npz",
                    }
                )
            print(
                f"extracted: {video_id} -> 26 segments A-Z "
                f"({result.n_video_frames} frames @ {fps:.2f} fps)"
            )
    write_manifest(rows, DATA / "manifest.csv")
    print(
        f"manifest written: {len(rows)} rows (columns: {', '.join(MANIFEST_COLUMNS)}); "
        f"{n_skipped} video(s) skipped (incomplete annotations)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
