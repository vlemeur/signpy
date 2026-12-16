#!/usr/bin/env python3
"""Render one contact sheet per video to spot-check the annotated letter chunks.

For every ``data/landmarks/<video_id>-<LETTER>.npz`` chunk (cut from
``data/annotations.csv`` timestamps by ``scripts/extract_corpus.py``), the
middle frame is drawn as a hand skeleton (MediaPipe 21 landmarks) in a
``data/preview/<video_id>.png`` sheet with one panel per letter A-Z.

User-run, offline, no extra needed (numpy + pillow only)::

    uv run --locked python scripts/visualize_chunks.py
"""

import sys
from pathlib import Path
from string import ascii_uppercase

import numpy as np
from PIL import Image, ImageDraw

DATA = Path("data")
LANDMARKS = DATA / "landmarks"
PREVIEW = DATA / "preview"

PANEL = 200
COLS = 7
MARGIN = 16

# MediaPipe hand topology: pairs of landmark indexes to connect.
HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]


def _representative_frame(frames: np.ndarray) -> np.ndarray:
    """Return the frame where the hand spans the largest area (clearest shape)."""
    spans = np.ptp(frames[:, :, :2], axis=1).max(axis=1)
    return frames[int(spans.argmax())]


def _draw_hand(draw: ImageDraw.ImageDraw, frame: np.ndarray, panel: int) -> None:
    """Draw one wrist-normalized hand frame, fitted and centered in the panel."""
    points = frame[:, :2] - frame[0, :2]  # wrist-relative
    low, high = points.min(axis=0), points.max(axis=0)
    size = float((high - low).max())
    scale = (panel - 2 * MARGIN) / size if size > 0 else 1.0
    center = (low + high) / 2
    xy = [
        (panel / 2 + (x - center[0]) * scale, panel / 2 - (y - center[1]) * scale)
        for x, y in points
    ]
    for a, b in HAND_CONNECTIONS:
        draw.line([xy[a], xy[b]], fill=(40, 40, 40), width=3)
    for x, y in xy:
        draw.ellipse([x - 3.5, y - 3.5, x + 3.5, y + 3.5], fill=(200, 30, 30))


def render_video(video_id: str, chunks: dict[str, Path]) -> Path:
    """Render the 26 letter panels of one video into a single PNG."""
    rows = (len(ascii_uppercase) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * PANEL, rows * (PANEL + 18)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, letter in enumerate(ascii_uppercase):
        panel_path = chunks.get(letter)
        col, row = index % COLS, index // COLS
        x0, y0 = col * PANEL, row * (PANEL + 18)
        draw.text((x0 + 6, y0 + 2), letter, fill="black")
        if panel_path is None:
            draw.text((x0 + 6, y0 + 20), "missing", fill="red")
            continue
        frames = np.load(panel_path)["frames"]
        panel_img = Image.new("RGB", (PANEL, PANEL), (245, 245, 245))
        _draw_hand(ImageDraw.Draw(panel_img), _representative_frame(frames), PANEL)
        sheet.paste(panel_img, (x0, y0 + 16))
    out = PREVIEW / f"{video_id}.png"
    sheet.save(out)
    return out


def main() -> int:
    """Render a contact sheet for every video that has extracted chunks."""
    if not LANDMARKS.exists():
        print(f"no {LANDMARKS}/ yet — run scripts/extract_corpus.py first")
        return 1
    PREVIEW.mkdir(parents=True, exist_ok=True)
    by_video: dict[str, dict[str, Path]] = {}
    for npz in sorted(LANDMARKS.glob("*-?.npz")):
        video_id, letter = npz.stem.rsplit("-", 1)
        by_video.setdefault(video_id, {})[letter] = npz
    for video_id, chunks in sorted(by_video.items()):
        out = render_video(video_id, chunks)
        print(f"{out} ({len(chunks)} chunks)")
    print(f"{len(by_video)} sheet(s) in {PREVIEW}/ — open them to eyeball the letters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
