#!/usr/bin/env python3
"""Shared helpers for the manual-annotation QA scripts.

Reads the tracked dataset definition files (``data/annotations.csv``,
``data/files.csv``) and validates the manual per-letter time intervals.
"""

import csv
import unicodedata
from pathlib import Path

DATA = Path("data")
VIDEOS = DATA / "videos"

LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def letter_is_valid(letter: str) -> bool:
    """Return True when ``letter`` is a single uppercase LSF alphabet letter."""
    return letter in LETTERS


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
