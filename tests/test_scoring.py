"""Tests for landmark normalization and hand geometry."""

import numpy as np
import pytest

from signpy.landmarks import scoring
from signpy.landmarks.scoring import HAND_LANDMARKS, normalize_hand_plain


def _fake_hand(spread: float = 1.0, seed: int = 0) -> np.ndarray:
    """Build a plausible hand shape of 21 landmarks."""
    rng = np.random.default_rng(seed)
    hand = rng.normal(size=(HAND_LANDMARKS, 3)) * spread
    hand[0] = (0.0, 0.0, 0.0)
    hand[9] = (0.0, -1.0, 0.0)
    return hand


def test_normalize_hand_plain_is_translation_and_scale_invariant() -> None:
    hand = _fake_hand()
    shifted = (hand + np.array([3.0, -2.0, 0.5])) * 2.5
    np.testing.assert_allclose(normalize_hand_plain(hand), normalize_hand_plain(shifted))


def test_normalize_hand_plain_keeps_rotation_and_chirality() -> None:
    hand = _fake_hand()
    angle = np.deg2rad(35.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated = hand.copy()
    rotated[:, :2] = rotated[:, :2] @ rotation.T
    # The in-plane rotation is NOT removed: it carries sign information.
    assert not np.allclose(normalize_hand_plain(hand), normalize_hand_plain(rotated))
    mirrored = hand.copy()
    mirrored[:, 0] = -mirrored[:, 0]
    np.testing.assert_allclose(
        normalize_hand_plain(mirrored)[:, 0], -normalize_hand_plain(hand)[:, 0]
    )


def test_normalize_hand_plain_rejects_degenerate_hands() -> None:
    hand = _fake_hand()
    hand[9] = hand[0]  # wrist and middle MCP overlap: zero scale
    with pytest.raises(ValueError, match="Hand scale is too small"):
        normalize_hand_plain(hand)
    with pytest.raises(ValueError, match="Expected 21 landmarks"):
        normalize_hand_plain(np.zeros((5, 3)))


def test_chirality_sign_flips_when_the_hand_is_mirrored() -> None:
    hand = _fake_hand()
    sign = scoring.chirality_sign(hand)
    assert sign != 0
    mirrored = hand.copy()
    mirrored[:, 0] *= -1.0
    assert scoring.chirality_sign(mirrored) == -sign


def test_chirality_sign_is_invariant_to_rotation_translation_and_scale() -> None:
    hand = _fake_hand()
    angle = np.deg2rad(35.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    transformed = hand.copy()
    transformed[:, :2] = transformed[:, :2] @ rotation.T
    transformed = transformed * 2.5 + np.array([3.0, -2.0, 0.5])
    assert scoring.chirality_sign(transformed) == scoring.chirality_sign(hand)


def test_hand_connections_cover_every_landmark() -> None:
    touched = {index for pair in scoring.HAND_CONNECTIONS for index in pair}
    assert touched == set(range(HAND_LANDMARKS))
