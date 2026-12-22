"""Gradio web app: continuous LSF fingerspelling recognition.

Gradio provides the page shell (cyberpunk theme, layout); the live capture
chain runs in the browser (``theme.APP_JS``): the camera auto-starts on page
load, MediaPipe Tasks Vision detects the hand at video frame rate and the
neon skeleton is drawn on the overlay canvas every frame. Every 300 ms the
first hand's landmarks are posted to ``/api/predict``, which runs the rolling
window and the predictor downloaded from the Hugging Face Hub, and returns
the prediction panel HTML.

Run with ``just run`` (http://localhost:7860). The host and port can be
overridden with the ``SIGNPY_HOST`` / ``SIGNPY_PORT`` environment variables.
"""

import os
from collections import deque
from typing import Any

import gradio as gr
import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from signpy.app.model import PredictorLike, load_predictor
from signpy.app.paths import PATH_LSF_ALPHABET
from signpy.app.theme import (
    APP_JS,
    cyberpunk_css,
    cyberpunk_theme,
    data_uri,
    footer_html,
    header_html,
    stage_html,
)
from signpy.bench.dataset import LETTERS
from signpy.landmarks.scoring import HAND_LANDMARKS

LIVE_WINDOW = 10  # frames kept for one prediction (1 s at the 100 ms cadence)
MIN_LIVE_FRAMES = 3  # frames required before the first prediction
EMPTY_STREAK_LIMIT = 6  # consecutive hand-less frames (600 ms) before the window clears
TOP_K = 5  # candidate letters displayed with their probabilities
RECENCY_DECAY = 0.75  # per-frame weight decay: the newest frame weighs 1, older fade

MODEL_UNAVAILABLE_HTML = (
    '<div class="signpy-info">Recognition model unavailable. '
    "Check the network connection or SIGNPY_MODEL_REPO.</div>"
)


class PredictRequest(BaseModel):
    """One live frame posted by the browser: the first hand's landmarks."""

    client_id: str = "default"
    landmarks: list[list[float]] = []


class LiveWindow:
    """Rolling window of landmark frames for one camera session."""

    def __init__(self, maxlen: int = LIVE_WINDOW) -> None:
        self.frames: deque[np.ndarray] = deque(maxlen=maxlen)
        self.empty_streak = 0

    def push(self, hand: np.ndarray | None) -> None:
        """Append one detected hand, or count a hand-less frame.

        The window is cleared after ``EMPTY_STREAK_LIMIT`` consecutive frames
        without a detected hand.
        """
        if hand is None:
            self.empty_streak += 1
            if self.empty_streak >= EMPTY_STREAK_LIMIT:
                self.frames.clear()
        else:
            self.empty_streak = 0
            self.frames.append(hand)

    def ready(self) -> bool:
        """Return whether the window holds enough frames for a prediction."""
        return len(self.frames) >= MIN_LIVE_FRAMES


def recency_weights(n_frames: int) -> np.ndarray:
    """Return exponential recency weights, oldest frame first.

    The newest frame weighs 1 and each older frame weighs ``RECENCY_DECAY``
    times less, so a newly signed letter dominates the panel within a few
    frames while ambiguous poses stay smoothed.
    """
    return RECENCY_DECAY ** np.arange(n_frames - 1, -1, -1, dtype=float)


def render_prediction(predictor: PredictorLike, window: LiveWindow) -> str:
    """Return the prediction panel HTML: predicted letter + top candidates."""
    if not window.ready():
        return (
            '<div class="signpy-info">Show your hand to the camera to start the recognition.</div>'
        )
    frames = np.array(list(window.frames))
    probabilities = predictor.probabilities(frames, recency_weights(len(frames)))
    top = [int(index) for index in np.argsort(probabilities)[::-1][:TOP_K]]
    rows = ""
    for index in top:
        letter = LETTERS[index]
        probability = float(probabilities[index])
        vignette = data_uri(PATH_LSF_ALPHABET / f"{letter}.png")
        rows += f"""
      <div class="signpy-row">
        <img src="{vignette}" class="signpy-vignette" alt="{letter}" />
        <span class="signpy-letter">{letter}</span>
        <div class="signpy-bar">
          <div class="signpy-bar-fill" style="width: {probability:.0%}"></div>
        </div>
        <span class="signpy-value">{probability:.0%}</span>
      </div>"""
    return f"""
    <div class="signpy-prediction">
      <div class="signpy-predicted">{LETTERS[top[0]]}</div>
      {rows}
    </div>"""


def predict_payload(
    client_id: str,
    landmarks: list[list[float]],
    predictor: PredictorLike | None,
    windows: dict[str, LiveWindow],
) -> str:
    """Consume one live frame and return the prediction panel HTML.

    ``landmarks`` is the first hand's 21 (x, y, z) points, or empty when no
    hand passed the browser's confidence filter. Malformed payloads (wrong
    point count) are ignored without touching the window.
    """
    window = windows.setdefault(client_id, LiveWindow())
    if predictor is None:
        return MODEL_UNAVAILABLE_HTML
    hand = None
    if landmarks:
        if len(landmarks) != HAND_LANDMARKS or any(len(point) != 3 for point in landmarks):
            return render_prediction(predictor, window)  # ignore malformed frames
        hand = np.asarray(landmarks, dtype=float)
    window.push(hand)
    try:
        return render_prediction(predictor, window)
    except ValueError:
        # Degenerate hand (zero scale): reset the window and re-render.
        window.frames.clear()
        window.empty_streak = 0
        return render_prediction(predictor, window)


def build_app(predictor: PredictorLike | None) -> gr.Blocks:
    """Build the Gradio page shell around an already-loaded predictor."""
    initial = (
        render_prediction(predictor, LiveWindow())
        if predictor is not None
        else MODEL_UNAVAILABLE_HTML
    )
    with gr.Blocks(title="SignPy") as demo:
        gr.HTML(header_html())
        gr.HTML(
            "Sign a letter of the LSF alphabet in front of the camera: "
            "the recognition runs continuously."
        )
        with gr.Row():
            with gr.Column(scale=3):
                gr.HTML(stage_html())
            with gr.Column(scale=2):
                gr.HTML(f'<div id="signpy-panel">{initial}</div>', elem_id="prediction")
        gr.HTML(footer_html(predictor.metrics if predictor is not None else {}))
    return demo


def make_server(predictor: PredictorLike | None) -> FastAPI:
    """Build the FastAPI server: the predict API plus the mounted Gradio page."""
    windows: dict[str, LiveWindow] = {}
    app = FastAPI()

    @app.post("/api/predict")
    def predict(payload: PredictRequest) -> dict[str, Any]:
        html = predict_payload(payload.client_id, payload.landmarks, predictor, windows)
        return {"html": html}

    demo = build_app(predictor)
    return gr.mount_gradio_app(
        app,
        demo,
        path="/",
        theme=cyberpunk_theme(),
        css=cyberpunk_css(),
        js=APP_JS,
        footer_links=[],  # no "built with Gradio" / API / settings / runs footer
        run_history=False,
    )


def server_address() -> tuple[str, int]:
    """Resolve the (host, port) to bind.

    Hugging Face Spaces sets ``SPACE_ID`` and proxies port 7860: bind all
    interfaces there. Local development binds localhost only. ``SIGNPY_HOST``
    / ``SIGNPY_PORT`` (and the conventional ``PORT``) override everything.
    """
    default_host = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    host = os.environ.get("SIGNPY_HOST", default_host)
    port = int(os.environ.get("SIGNPY_PORT", os.environ.get("PORT", "7860")))
    return host, port


def main() -> None:
    """Load the predictor and serve the app (http://localhost:7860 by default)."""
    try:
        predictor = load_predictor()
    except Exception as error:  # offline, unknown repo, unreadable artifact
        print(f"Recognition model unavailable: {error}")
        predictor = None
    app = make_server(predictor)
    host, port = server_address()
    print(f"SignPy running on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
