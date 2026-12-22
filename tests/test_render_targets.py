"""Tests for the target-image renderer (offline, synthetic dataset)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from signpy.bench.render_targets import (
    BACKGROUND,
    LINE_COLOR,
    POINT_COLOR,
    letter_representatives,
    main,
    render_letter,
    shape_view,
)
from signpy.bench.synth import write_synthetic_dataset


def test_letter_representatives_cover_the_dataset_letters(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, letters="ABCDE", n_frames=3)
    representatives = letter_representatives(tmp_path)
    assert set(representatives) == set("ABCDE")
    assert representatives["A"].shape == (21, 3)
    assert not np.allclose(representatives["A"], 0.0)


def test_shape_view_fits_the_shape_with_a_margin() -> None:
    shape = np.zeros((21, 3))
    shape[:, 0] = np.linspace(0.0, 1.0, 21)
    shape[:, 1] = np.linspace(0.0, 2.0, 21)
    xmin, xmax, ymin, ymax = shape_view(shape, margin=0.5)
    # Data bounds are x [0, 1], y [0, 2]; a 0.5 margin expands them by half.
    assert xmin == pytest.approx(-0.5)
    assert xmax == pytest.approx(1.5)
    assert ymin == pytest.approx(-1.0)
    assert ymax == pytest.approx(3.0)


def test_render_letter_draws_a_skeleton_on_the_dark_card() -> None:
    rng = np.random.default_rng(0)
    shape = rng.normal(size=(21, 3))
    image = render_letter(shape, "B", mirror=False)
    assert image.size == (600, 800)
    pixels = np.asarray(image).reshape(-1, 3)
    non_background = int(np.any(pixels != BACKGROUND, axis=1).sum())
    assert non_background > 500  # lines, points and label are actually drawn


def test_render_letter_mirrored_asymmetric_shape_stays_inside_the_frame() -> None:
    """A hand living on positive x only must not be clipped once mirrored."""
    shape = np.zeros((21, 3))
    shape[:, 0] = np.linspace(0.3, 1.0, 21)  # asymmetric: x > 0 everywhere
    shape[:, 1] = np.linspace(-0.5, 0.5, 21)
    image = render_letter(shape, "A", mirror=True)
    pixels = np.asarray(image)
    skeleton = np.all(pixels == LINE_COLOR, axis=2) | np.all(pixels == POINT_COLOR, axis=2)
    xs = np.where(skeleton)[1]
    ys = np.where(skeleton)[0]
    assert len(xs) > 0
    assert xs.min() > 0 and xs.max() < image.size[0] - 1
    assert ys.min() > 0 and ys.max() < image.size[1] - 1


def test_render_targets_on_synthetic_dataset(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path, letters="ABCDE", n_frames=3)
    output = tmp_path / "targets"
    assert main(["--root", str(tmp_path), "--output", str(output)]) == 0
    for letter in "ABCDE":
        path = output / f"{letter}.png"
        assert path.is_file(), letter
        with Image.open(path) as image:
            assert image.size == (600, 800)
