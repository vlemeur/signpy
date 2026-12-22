"""Tests for landmark normalization and capture-payload parsing."""

import numpy as np
import pytest

from signpy.landmarks import scoring
from signpy.landmarks.scoring import (
    HAND_LANDMARKS,
    frames_from_payload,
    normalize_hand_plain,
)


def _fake_hand(spread: float = 1.0, seed: int = 0) -> np.ndarray:
    """Build a plausible hand shape of 21 landmarks."""
    rng = np.random.default_rng(seed)
    hand = rng.normal(size=(HAND_LANDMARKS, 3)) * spread
    hand[0] = (0.0, 0.0, 0.0)
    hand[9] = (0.0, -1.0, 0.0)
    return hand


def _payload(frames: list[list[list[float]] | None]) -> dict:
    """Build a capture payload; None marks a frame without a hand."""
    return {
        "status": "live",
        "frames": [
            {
                "timeMs": index,
                "hands": (
                    []
                    if frame is None
                    else [
                        {
                            "handedness": "Right",
                            "landmarks": [{"x": x, "y": y, "z": z} for x, y, z in frame],
                        }
                    ]
                ),
            }
            for index, frame in enumerate(frames)
        ],
    }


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


def test_hand_from_frame_rejects_invalid_frames() -> None:
    assert scoring.hand_from_frame({"hands": []}) is None
    assert scoring.hand_from_frame({}) is None
    short = {"hands": [{"landmarks": [{"x": 0.0, "y": 0.0, "z": 0.0}] * 5}]}
    assert scoring.hand_from_frame(short) is None


def test_hand_connections_cover_every_landmark() -> None:
    touched = {index for pair in scoring.HAND_CONNECTIONS for index in pair}
    assert touched == set(range(HAND_LANDMARKS))


def test_hand_from_frame_extracts_first_hand() -> None:
    hand = _fake_hand()
    frame = {
        "hands": [
            {"handedness": "Right", "landmarks": [{"x": x, "y": y, "z": z} for x, y, z in hand]}
        ]
    }
    extracted = scoring.hand_from_frame(frame)
    assert extracted is not None
    np.testing.assert_allclose(extracted, hand)


def test_frames_from_payload_keeps_only_valid_hands() -> None:
    hand = _fake_hand()
    short = hand[:5]
    frames = frames_from_payload(_payload([hand.tolist(), None, short.tolist(), hand.tolist()]))
    assert len(frames) == 2
    assert frames[0].shape == (HAND_LANDMARKS, 3)


def test_frames_from_payload_on_empty_capture() -> None:
    assert frames_from_payload({"status": "live", "frames": []}) == []
    assert frames_from_payload({}) == []
