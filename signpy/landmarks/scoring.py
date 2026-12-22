"""Landmark constants, hand normalization and capture-payload parsing.

Only what the benchmark models and the live recognition app need: the
landmark indexes, the ``plain`` normalization used as model features, and the
parsing of the frames streamed by the capture component.
"""

from typing import Any

import numpy as np

WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
PINKY_MCP = 17
HAND_LANDMARKS = 21

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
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
)


def normalize_hand_plain(landmarks: np.ndarray) -> np.ndarray:
    """Wrist-relative, scale-normalized hand, without rotation or mirroring.

    ``landmarks`` has shape ``(21, 3)``. The in-plane rotation is left as-is:
    the wrist-to-middle-MCP direction is noisy across finger poses, so rotating
    on it hurts cross-signer generalization. Used by the benchmark models and
    the app predictor, so training and inference see identical features.
    """
    if landmarks.shape != (HAND_LANDMARKS, 3):
        msg = f"Expected {HAND_LANDMARKS} landmarks, got shape {landmarks.shape}."
        raise ValueError(msg)
    wrist = landmarks[WRIST]
    scale = np.linalg.norm(landmarks[MIDDLE_MCP] - wrist)
    if scale < 1e-6:
        msg = "Hand scale is too small: the wrist and middle MCP landmarks overlap."
        raise ValueError(msg)
    return (landmarks - wrist) / scale


def chirality_sign(landmarks: np.ndarray) -> int:
    """Return the chirality sign of one hand: -1, 0 or +1.

    The signed area of the (wrist -> index MCP, wrist -> pinky MCP) vectors of
    the plain-normalized hand. It is invariant to translation, scale and
    in-plane rotation, and flips when the hand is mirrored left/right, so it
    captures the hand chirality *as seen by the camera* — anatomical hand and
    palm orientation combined, which cannot be separated from landmarks alone.
    Returns 0 when the vectors are collinear.
    """
    normalized = normalize_hand_plain(landmarks)
    index = normalized[INDEX_MCP]
    pinky = normalized[PINKY_MCP]
    area = index[0] * pinky[1] - index[1] * pinky[0]
    return int(np.sign(area))


def hand_from_frame(frame: dict[str, Any]) -> np.ndarray | None:
    """Return the first detected hand of a frame as an array, or None."""
    hands = frame.get("hands") or []
    if not hands:
        return None
    landmarks = hands[0].get("landmarks") or []
    if len(landmarks) != HAND_LANDMARKS:
        return None
    return np.array([[point["x"], point["y"], point["z"]] for point in landmarks], dtype=float)


def frames_from_payload(payload: dict[str, Any]) -> list[np.ndarray]:
    """Extract the first detected hand of each frame from a capture payload."""
    frames = []
    for frame in payload.get("frames", []):
        hand = hand_from_frame(frame)
        if hand is not None:
            frames.append(hand)
    return frames
