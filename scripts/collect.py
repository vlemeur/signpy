#!/usr/bin/env python3
"""Collect public LSF alphabet videos from YouTube (manual, user-run step).

Reads URLs from a text file (one per line, ``#`` comments), skips channels
listed in ``data/opt_out.txt`` (opt-out, retrait sur issue), downloads each
video into ``data/videos/`` with yt-dlp and records the source in
``data/sources.csv`` with credits.

Legal basis: exception for text and data mining, directive UE 2019/790
art. 4. The published source list lives in ``reports/sources.md``.

Usage::

    uv run --locked --group collect python scripts/collect.py data/urls.txt
"""

import csv
import subprocess
import sys
from pathlib import Path

DATA = Path("data")
VIDEOS = DATA / "videos"
SOURCES = DATA / "sources.csv"
OPT_OUT = DATA / "opt_out.txt"


def load_urls(path: Path) -> list[str]:
    """Return the URLs of a text file, skipping blanks and comments."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def load_opt_out() -> set[str]:
    """Return the normalized channel names that opted out."""
    if not OPT_OUT.exists():
        return set()
    return {
        line.strip().lower()
        for line in OPT_OUT.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def channel_of(url: str) -> str:
    """Extract the channel handle from a YouTube URL (best effort)."""
    for part in url.rstrip("/").split("/"):
        if part.startswith("@"):
            return part.lower()
    return ""


def download(url: str) -> dict[str, str]:
    """Download one video with yt-dlp and return its source record."""
    VIDEOS.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "-f",
        "mp4[height<=720]/best[height<=720]",
        "-o",
        str(VIDEOS / "%(id)s.%(ext)s"),
        "--print",
        "after_move:%(id)s|%(title)s|%(channel)s|%(webpage_url)s",
        url,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    video_id, title, channel, webpage_url = completed.stdout.strip().splitlines()[-1].split("|")
    return {
        "video_id": video_id,
        "url": webpage_url,
        "channel": channel,
        "title": title,
        "file": f"videos/{video_id}.mp4",
    }


def main() -> int:
    """Download every non-opted-out URL and append the sources CSV."""
    urls_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "urls.txt"
    opt_out = load_opt_out()
    SOURCES.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if SOURCES.exists():
        with SOURCES.open(newline="", encoding="utf-8") as stream:
            existing = {row["video_id"] for row in csv.DictReader(stream)}
    with SOURCES.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["video_id", "url", "channel", "title", "file"])
        if not existing:
            writer.writeheader()
        for url in load_urls(urls_path):
            if channel_of(url) in opt_out:
                print(f"opt-out, skipped: {url}")
                continue
            record = download(url)
            if record["video_id"] in existing:
                continue
            writer.writerow(record)
            print(f"collected: {record['video_id']} ({record['channel']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
