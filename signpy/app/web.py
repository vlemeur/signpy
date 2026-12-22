"""Gradio web app: continuous LSF fingerspelling recognition.

The whole app is a standard Gradio Blocks app served by ``demo.launch()`` —
no custom server. The live capture chain runs in the browser
(``theme.APP_JS``): the camera auto-starts on page load, MediaPipe Tasks
Vision detects the hand at video frame rate and the neon skeleton is drawn
on the overlay canvas every frame. Each detected frame's landmarks are
written into a hidden textbox; a ``gr.Timer`` ticks every ``SEND_MS`` and
runs the rolling window and the predictor downloaded from the Hugging Face
Hub, rendering the prediction panel. The window lives in a ``gr.State``, so
each browser session gets its own.

Run with ``just run`` (http://localhost:7860). The host and port can be
overridden with the ``SIGNPY_HOST`` / ``SIGNPY_PORT`` environment variables
(``GRADIO_SERVER_NAME`` / ``GRADIO_SERVER_PORT`` and ``PORT`` are honored
too, which is how Hugging Face Spaces conveys them).
"""

import json
import os
from collections import deque

import gradio as gr
import numpy as np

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
from signpy.app.zerogpu import GPU_DECORATED, heartbeat
from signpy.bench.dataset import LETTERS
from signpy.landmarks.scoring import HAND_LANDMARKS

SEND_MS = 100  # prediction cadence: the gr.Timer tick interval
LIVE_WINDOW = 10  # frames kept for one prediction (1 s at the 100 ms cadence)
MIN_LIVE_FRAMES = 3  # frames required before the first prediction
EMPTY_STREAK_LIMIT = 6  # consecutive hand-less frames (600 ms) before the window clears
TOP_K = 5  # candidate letters displayed with their probabilities
RECENCY_DECAY = 0.75  # per-frame weight decay: the newest frame weighs 1, older fade

MODEL_UNAVAILABLE_HTML = (
    '<div class="signpy-info">Recognition model unavailable. '
    "Check the network connection or SIGNPY_MODEL_REPO.</div>"
)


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


def predict_step(landmarks_json: str, predictor: PredictorLike | None, window: LiveWindow) -> str:
    """Consume one live frame and return the prediction panel HTML.

    ``landmarks_json`` is the JSON-encoded first hand's 21 (x, y, z) points,
    or an empty list when no hand passed the browser's confidence filter.
    Malformed payloads (unparseable JSON, wrong point count) are ignored
    without touching the window.
    """
    if predictor is None:
        return MODEL_UNAVAILABLE_HTML
    try:
        landmarks = json.loads(landmarks_json) if landmarks_json else []
    except json.JSONDecodeError:
        return render_prediction(predictor, window)  # ignore unparseable frames
    if not isinstance(landmarks, list):
        return render_prediction(predictor, window)
    hand = None
    if landmarks:
        if len(landmarks) != HAND_LANDMARKS or any(
            not isinstance(point, list) or len(point) != 3 for point in landmarks
        ):
            return render_prediction(predictor, window)  # ignore malformed frames
        if not all(isinstance(coord, (int, float)) for point in landmarks for coord in point):
            return render_prediction(predictor, window)  # ignore non-numeric frames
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
    """Build the Gradio app: page shell plus the live prediction loop.

    The browser writes each detected frame into the hidden ``signpy-landmarks``
    textbox (see ``theme.APP_JS``); the ``gr.Timer`` ticks every ``SEND_MS``
    and renders the panel into the ``prediction`` HTML component. The rolling
    window lives in a ``gr.State``: one per browser session, cleaned up when
    the session ends.
    """
    initial = (
        render_prediction(predictor, LiveWindow())
        if predictor is not None
        else MODEL_UNAVAILABLE_HTML
    )

    def tick(landmarks_json: str, window: LiveWindow | None) -> tuple[str, LiveWindow]:
        window = window if window is not None else LiveWindow()
        return predict_step(landmarks_json, predictor, window), window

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
                prediction = gr.HTML(initial, elem_id="prediction")
        landmarks_box = gr.Textbox(elem_id="signpy-landmarks", label="landmarks")
        window_state = gr.State(None)
        timer = gr.Timer(SEND_MS / 1000)
        timer.tick(
            tick,
            inputs=[landmarks_box, window_state],
            outputs=[prediction, window_state],
            queue=False,  # direct round-trip: no queue wait on the live cadence
        )
        gr.HTML(footer_html(predictor.metrics if predictor is not None else {}))
        if GPU_DECORATED:
            # The ZeroGPU runtime requires a @spaces.GPU function at startup.
            # This hidden button wires the never-called heartbeat into the
            # app's dependencies so the runtime can detect it. Never clicked:
            # no GPU quota is ever consumed.
            gpu_button = gr.Button("gpu-heartbeat", elem_id="signpy-gpu-heartbeat")
            gpu_button.click(heartbeat, inputs=None, outputs=None, queue=False)
    return demo


def server_address() -> tuple[str, int]:
    """Resolve the (host, port) to bind.

    Hugging Face Spaces sets ``SPACE_ID`` and conveys the expected address
    through ``GRADIO_SERVER_NAME`` / ``GRADIO_SERVER_PORT``: bind all
    interfaces there. Local development binds localhost only.
    ``SIGNPY_HOST`` / ``SIGNPY_PORT`` override everything.
    """
    default_host = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    host = os.environ.get("SIGNPY_HOST") or os.environ.get("GRADIO_SERVER_NAME") or default_host
    port = int(
        os.environ.get("SIGNPY_PORT")
        or os.environ.get("GRADIO_SERVER_PORT")
        or os.environ.get("PORT")
        or "7860"
    )
    return host, port


def create_demo() -> gr.Blocks:
    """Load the predictor and build the app into one Blocks object.

    Kept separate from ``main()`` so entry points can hold the demo at module
    level: the Spaces runtime attaches a reloader that looks up a
    module-level ``demo`` Blocks object in ``__main__``.
    """
    try:
        predictor = load_predictor()
    except Exception as error:  # offline, unknown repo, unreadable artifact
        print(f"Recognition model unavailable: {error}")
        predictor = None
    return build_app(predictor)


def main(demo: gr.Blocks | None = None) -> None:
    """Serve the app (http://localhost:7860 by default)."""
    if demo is None:
        demo = create_demo()
    host, port = server_address()
    print(f"SignPy running on http://{host}:{port}")
    demo.launch(
        server_name=host,
        server_port=port,
        theme=cyberpunk_theme(),
        css=cyberpunk_css(),
        js=APP_JS,
        footer_links=[],  # no "built with Gradio" / API / settings footer
        run_history=False,
        ssr_mode=False,  # no Node front proxy: this webcam app is fully client-side
    )


if __name__ == "__main__":
    main()
