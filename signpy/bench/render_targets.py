"""Render per-letter hand-skeleton target images from the dataset.

For each letter, one representative real hand shape is drawn as a neon
skeleton on a dark card, in the style of the app: the **medoid** of the
letter's normalized frames in the tuning pool (train + validation signers,
never the sealed test split) — the real frame closest to the letter's mean
shape. A real frame stays sharp, where the mean itself blurs fingers together
across signers and hand orientations.

The view fits each shape with a margin, so every vignette fills its card.
``--mirror`` (default) flips x so the targets match the mirrored selfie video
of the capture component; use ``--no-mirror`` to render in raw landmark space.

Usage (user-run)::

    uv run --locked python -m signpy.bench.render_targets \
        --root data --output data/alphabet_skeletons
    just render-targets   # same, preview in data/alphabet_skeletons/
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from signpy.bench.dataset import LETTERS, load_dataset
from signpy.bench.tune import tuning_pool
from signpy.landmarks.scoring import HAND_CONNECTIONS, HAND_LANDMARKS

IMAGE_WIDTH = 600
IMAGE_HEIGHT = 800
BACKGROUND = (10, 10, 15)  # #0a0a0f, the app dark background
LINE_COLOR = (227, 230, 87)  # #e3e657, neon yellow
POINT_COLOR = (255, 0, 128)  # #ff0080, hot pink
LABEL_COLOR = (255, 107, 0)  # #ff6b00, electric orange
LINE_WIDTH = 6
POINT_RADIUS = 9
VIEW_MARGIN = 0.15  # fraction of the data bounds added around every shape
PATH_FONT = Path(__file__).resolve().parent.parent / "static" / "fonts" / "Orbitron-Bold.ttf"

View = tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)


def letter_representatives(root: Path) -> dict[str, np.ndarray]:
    """Return one representative real hand shape per letter, shape ``(21, 3)``.

    Letters absent from the tuning pool are skipped.
    """
    samples = load_dataset(root / "annotations.csv", root / "landmarks")
    pool = tuning_pool(samples)
    frames_by_letter: dict[int, list[np.ndarray]] = {}
    for sample in pool:
        frames = sample.plain().reshape(-1, HAND_LANDMARKS * 3)
        frames_by_letter.setdefault(sample.label, []).append(frames)
    representatives = {}
    for index, letter in enumerate(LETTERS):
        chunks = frames_by_letter.get(index)
        if not chunks:
            continue
        frames = np.concatenate(chunks)
        mean = frames.mean(axis=0)
        medoid = frames[np.argmin(((frames - mean) ** 2).sum(axis=1))]
        representatives[letter] = medoid.reshape(HAND_LANDMARKS, 3)
    return representatives


def shape_view(shape: np.ndarray, margin: float = VIEW_MARGIN) -> View:
    """Return the ``(xmin, xmax, ymin, ymax)`` view fitting one shape."""
    points = shape[:, :2]
    xmin, ymin = points.min(axis=0)
    xmax, ymax = points.max(axis=0)
    margin_x = max((xmax - xmin) * margin, 0.1)
    margin_y = max((ymax - ymin) * margin, 0.1)
    return xmin - margin_x, xmax + margin_x, ymin - margin_y, ymax + margin_y


def render_letter(shape: np.ndarray, letter: str, mirror: bool = True) -> Image.Image:
    """Draw one letter's shape as a neon skeleton on a dark card.

    The view fits the shape with a margin, so every vignette fills its card.
    Mirroring flips the shape itself, before the view is computed: negating x
    only at draw time would push an asymmetric hand outside the fitted view.
    """
    if mirror:
        shape = shape.copy()
        shape[:, 0] *= -1.0
    xmin, xmax, ymin, ymax = shape_view(shape)
    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    scale = min(IMAGE_WIDTH / (xmax - xmin), IMAGE_HEIGHT / (ymax - ymin))
    offset_x = (IMAGE_WIDTH - (xmax - xmin) * scale) / 2
    offset_y = (IMAGE_HEIGHT - (ymax - ymin) * scale) / 2

    def to_pixel(point: np.ndarray) -> tuple[float, float]:
        return offset_x + (point[0] - xmin) * scale, offset_y + (point[1] - ymin) * scale

    points = [to_pixel(point) for point in shape]
    for start, end in HAND_CONNECTIONS:
        draw.line([points[start], points[end]], fill=LINE_COLOR, width=LINE_WIDTH)
    for x, y in points:
        draw.ellipse(
            [x - POINT_RADIUS, y - POINT_RADIUS, x + POINT_RADIUS, y + POINT_RADIUS],
            fill=POINT_COLOR,
        )
    try:
        font = ImageFont.truetype(str(PATH_FONT), size=72)
    except OSError:
        font = ImageFont.load_default()
    draw.text((24, 16), letter, fill=LABEL_COLOR, font=font)
    return image


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: render every letter's target image into ``--output``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/alphabet_skeletons"))
    parser.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="flip x so targets match the mirrored selfie video (default: true)",
    )
    args = parser.parse_args(argv)

    representatives = letter_representatives(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    for letter, shape in representatives.items():
        render_letter(shape, letter, mirror=args.mirror).save(args.output / f"{letter}.png")
    print(f"rendered {len(representatives)} letter targets in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
