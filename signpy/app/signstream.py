"""Build the SignPy Streamlit application: continuous LSF fingerspelling recognition."""

from collections import deque
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

from signpy.app.capture import sign_capture
from signpy.app.model import Predictor, load_predictor
from signpy.app.paths import PATH_LOGO, PATH_LSF_ALPHABET
from signpy.bench.dataset import LETTERS
from signpy.landmarks.scoring import hand_from_frame

LIVE_WINDOW = 15  # frames kept for one prediction (~5 s at one frame per 300 ms)
MIN_LIVE_FRAMES = 3  # frames required before the first prediction
EMPTY_STREAK_LIMIT = 3  # consecutive hand-less frames before the window is cleared
TOP_K = 5  # candidate letters displayed with their probabilities


@st.cache_resource
def _cached_predictor() -> Predictor:
    """Load the recognition model once; the HF download is cached on disk."""
    return load_predictor()


def _consume_live_payload(payload: dict[str, Any] | None) -> None:
    """Append the new live frames of ``payload`` to the rolling window.

    Frames are deduplicated by their ``timeMs`` timestamp: the component value
    persists across reruns, so the same frame must not be appended twice. The
    window is cleared after several consecutive frames without a detected hand.
    """
    if not payload or payload.get("status") != "live":
        return
    window = st.session_state.setdefault("live_frames", deque(maxlen=LIVE_WINDOW))
    last_time = st.session_state.get("live_last_time_ms", -1)
    empty_streak = st.session_state.get("live_empty_streak", 0)
    for frame in payload.get("frames", []):
        time_ms = int(frame.get("timeMs", 0))
        if time_ms <= last_time:
            continue
        last_time = time_ms
        hand = hand_from_frame(frame)
        if hand is None:
            empty_streak += 1
            if empty_streak >= EMPTY_STREAK_LIMIT:
                window.clear()
        else:
            empty_streak = 0
            window.append(hand)
    st.session_state["live_last_time_ms"] = last_time
    st.session_state["live_empty_streak"] = empty_streak


def dactylology_page() -> None:
    """Render the LSF dactylology tab: continuous letter recognition."""
    st.header("LSF Dactylology")
    st.write(
        "Sign a letter of the LSF alphabet in front of the camera: "
        "the recognition runs continuously, no capture button needed."
    )
    try:
        predictor = _cached_predictor()
    except Exception as error:  # offline, unknown repo, unreadable artifact
        st.warning(f"Recognition model unavailable: {error}")
        return
    video_column, result_column = st.columns([3, 2])
    with video_column:
        _consume_live_payload(sign_capture(key="dactylology"))
    with result_column:
        _show_prediction(predictor)


def _show_prediction(predictor: Predictor) -> None:
    """Render the predicted letter and the top candidate probabilities."""
    window = st.session_state.get("live_frames", deque(maxlen=LIVE_WINDOW))
    if len(window) < MIN_LIVE_FRAMES:
        st.info("Show your hand to the camera to start the recognition.")
        return
    probabilities = predictor.probabilities(np.array(list(window)))
    top = [int(index) for index in np.argsort(probabilities)[::-1][:TOP_K]]
    st.metric("Predicted letter", LETTERS[top[0]])
    for index in top:
        letter = LETTERS[index]
        probability = float(probabilities[index])
        thumb, name, bar, value = st.columns([1, 1, 3, 1])
        thumb.image(str(PATH_LSF_ALPHABET / f"{letter}.png"), width=50)
        name.write(f"**{letter}**")
        bar.progress(probability)
        value.write(f"{probability:.0%}")
    st.caption("Letter drawings: Alphabet LSF chart (public domain), via Wikimedia Commons")
    metrics = predictor.metrics
    test_macro = metrics.get("test_macro_top1")
    if test_macro is not None:
        st.caption(
            f"Model {predictor.name}: macro top-1 {test_macro:.3f} on the sealed test split "
            f"({metrics.get('test_samples', '?')} clips, scored once). Probabilities are "
            "averaged over the live frame window."
        )


def main() -> None:
    """Configure the application and run the selected page."""
    with Image.open(PATH_LOGO) as logo:
        st.set_page_config(page_title="SignPy", layout="wide", page_icon=logo)
        st.sidebar.image(logo, caption="SignPy", width=150)
    st.sidebar.info("Continuous LSF fingerspelling recognition.")
    page = st.navigation(
        [st.Page(dactylology_page, title="LSF Dactylology", default=True)],
        position="top",
    )
    page.run()


if __name__ == "__main__":
    main()
