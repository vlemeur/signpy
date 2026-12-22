"""Tests for the Gradio web app (offline, fake predictor)."""

import ast
import importlib.util
import json
import socket
import urllib.request
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pytest

from signpy.app.model import load_predictor
from signpy.app.paths import PATH_LSF_ALPHABET
from signpy.app.theme import (
    APP_JS,
    BG_DARK,
    NEON,
    PINK,
    cyberpunk_css,
    cyberpunk_theme,
    footer_html,
    header_html,
    stage_html,
)
from signpy.app.web import (
    EMPTY_STREAK_LIMIT,
    LIVE_WINDOW,
    MODEL_UNAVAILABLE_HTML,
    RECENCY_DECAY,
    SEND_MS,
    LiveWindow,
    build_app,
    predict_step,
    recency_weights,
    render_prediction,
    server_address,
)
from signpy.bench.artifact import save_artifact
from signpy.bench.dataset import LETTERS, motion_features
from signpy.bench.models import GRUMotionModel, MLPModel
from signpy.landmarks.scoring import HAND_LANDMARKS, normalize_hand_plain


def _fake_hand(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hand = rng.normal(size=(HAND_LANDMARKS, 3))
    hand[0] = (0.0, 0.0, 0.0)
    hand[9] = (0.0, -1.0, 0.0)
    return hand


def _landmarks(seed: int = 0) -> list[list[float]]:
    return _fake_hand(seed).tolist()


class _FakePredictor:
    name = "mlp"
    metrics = {"test_macro_top1": 0.75, "test_samples": 15}

    def probabilities(
        self, frames: np.ndarray, frame_weights: np.ndarray | None = None
    ) -> np.ndarray:
        probs = np.full(len(LETTERS), 0.01)
        probs[1] = 0.6  # B
        probs[0] = 0.2  # A
        return probs / probs.sum()


def test_lsf_alphabet_vignettes_are_packaged() -> None:
    """Every letter needs its target vignette, plus the credit file."""
    assert (PATH_LSF_ALPHABET / "CREDITS.md").is_file()
    for letter in LETTERS:
        assert (PATH_LSF_ALPHABET / f"{letter}.png").is_file(), letter


def test_live_window_needs_min_frames_and_rolls() -> None:
    window = LiveWindow()
    assert not window.ready()
    window.push(_fake_hand())
    window.push(_fake_hand())
    assert not window.ready()
    window.push(_fake_hand())
    assert window.ready()
    for index in range(LIVE_WINDOW + 5):
        window.push(_fake_hand(seed=index))
    assert len(window.frames) == LIVE_WINDOW


def test_live_window_clears_after_consecutive_empty_frames() -> None:
    window = LiveWindow()
    for _ in range(3):
        window.push(_fake_hand())
    window.push(None)
    assert len(window.frames) == 3  # one empty frame does not clear
    for _ in range(EMPTY_STREAK_LIMIT - 1):
        window.push(None)
    assert len(window.frames) == 0
    assert not window.ready()
    window.push(_fake_hand())
    assert window.empty_streak == 0


def test_render_prediction_shows_top_candidates() -> None:
    window = LiveWindow()
    for _ in range(3):
        window.push(_fake_hand())
    html = render_prediction(_FakePredictor(), window)
    assert 'signpy-predicted">B<' in html
    assert html.count("signpy-row") == 5
    assert "data:image/png;base64" in html  # vignettes embedded
    assert "58%" in html  # top candidate probability (0.6 / 1.04 normalized)


def test_render_prediction_waits_for_enough_frames() -> None:
    html = render_prediction(_FakePredictor(), LiveWindow())
    assert "Show your hand" in html
    assert "signpy-predicted" not in html


def test_recency_weights_favor_the_newest_frame() -> None:
    weights = recency_weights(4)
    assert weights[-1] == 1.0  # the newest frame weighs 1
    assert weights[0] == pytest.approx(RECENCY_DECAY**3)
    assert list(weights) == sorted(weights)  # monotone toward the newest frame


def test_render_prediction_passes_recency_weights() -> None:
    class _RecordingPredictor(_FakePredictor):
        received: np.ndarray | None = None

        def probabilities(
            self, frames: np.ndarray, frame_weights: np.ndarray | None = None
        ) -> np.ndarray:
            self.received = frame_weights
            return super().probabilities(frames, frame_weights)

    predictor = _RecordingPredictor()
    window = LiveWindow()
    for seed in range(3):
        window.push(_fake_hand(seed))
    render_prediction(predictor, window)
    assert predictor.received is not None
    np.testing.assert_allclose(predictor.received, recency_weights(3))


def test_predict_step_predicts_after_min_frames() -> None:
    window = LiveWindow()
    predictor = _FakePredictor()
    html = predict_step(json.dumps(_landmarks()), predictor, window)
    assert "Show your hand" in html  # not enough frames yet
    predict_step(json.dumps(_landmarks(1)), predictor, window)
    html = predict_step(json.dumps(_landmarks(2)), predictor, window)
    assert 'signpy-predicted">B<' in html
    assert len(window.frames) == 3


def test_predict_step_clears_window_on_handless_frames() -> None:
    window = LiveWindow()
    predictor = _FakePredictor()
    for seed in range(3):
        predict_step(json.dumps(_landmarks(seed)), predictor, window)
    assert len(window.frames) == 3
    for _ in range(EMPTY_STREAK_LIMIT):
        html = predict_step("[]", predictor, window)
    assert len(window.frames) == 0
    assert "Show your hand" in html


def test_predict_step_ignores_malformed_frames() -> None:
    window = LiveWindow()
    predictor = _FakePredictor()
    html = predict_step(json.dumps([[0.0, 0.0, 0.0]] * 5), predictor, window)
    assert len(window.frames) == 0  # wrong point count: frame ignored
    assert "Show your hand" in html
    html = predict_step("not json", predictor, window)  # unparseable: ignored too
    assert len(window.frames) == 0
    assert "Show your hand" in html


def test_predict_step_without_predictor_reports_unavailable() -> None:
    html = predict_step(json.dumps(_landmarks()), None, LiveWindow())
    assert html == MODEL_UNAVAILABLE_HTML


class _ValidatingPredictor(_FakePredictor):
    """Fake predictor that normalizes frames like the real Predictor does."""

    def probabilities(
        self, frames: np.ndarray, frame_weights: np.ndarray | None = None
    ) -> np.ndarray:
        for frame in frames:
            normalize_hand_plain(frame)  # raises ValueError on degenerate hands
        return super().probabilities(frames, frame_weights)


def test_predict_step_resets_window_on_degenerate_hand() -> None:
    window = LiveWindow()
    predictor = _ValidatingPredictor()
    for seed in range(3):
        predict_step(json.dumps(_landmarks(seed)), predictor, window)
    degenerate = _fake_hand().tolist()
    for point in degenerate:
        point[0] = point[1] = point[2] = 0.0  # zero scale everywhere
    html = predict_step(json.dumps(degenerate), predictor, window)
    assert len(window.frames) == 0
    assert "Show your hand" in html


def test_build_app_constructs_blocks_offline() -> None:
    demo = build_app(_FakePredictor())
    assert isinstance(demo, gr.Blocks)
    assert isinstance(build_app(None), gr.Blocks)


def test_build_app_wires_the_live_loop() -> None:
    """The app must wire the hidden field, the per-session state and the timer."""
    demo = build_app(_FakePredictor())
    blocks = list(demo.blocks.values())
    timers = [block for block in blocks if isinstance(block, gr.Timer)]
    assert len(timers) == 1
    assert timers[0].value == pytest.approx(SEND_MS / 1000)
    assert any(isinstance(block, gr.State) for block in blocks)
    boxes = [
        block
        for block in blocks
        if isinstance(block, gr.Textbox) and block.elem_id == "signpy-landmarks"
    ]
    assert len(boxes) == 1
    assert len(demo.fns) >= 1  # the timer tick dependency
    # Locally the spaces package is absent: no ZeroGPU heartbeat button.
    assert not any(getattr(block, "elem_id", None) == "signpy-gpu-heartbeat" for block in blocks)


def test_zerogpu_heartbeat_is_a_no_op_locally() -> None:
    """Without the spaces package (local dev, Docker), the workaround is inert."""
    from signpy.app.zerogpu import GPU_DECORATED, heartbeat

    assert not GPU_DECORATED
    assert heartbeat() is None  # callable, never called by the app


def test_launch_serves_the_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """The exact launch() call of main() must serve the app (offline localhost)."""
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    demo = build_app(_FakePredictor())
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        theme=cyberpunk_theme(),
        css=cyberpunk_css(),
        js=APP_JS,
        footer_links=[],
        run_history=False,
        ssr_mode=False,
        prevent_thread_lock=True,
        quiet=True,
    )
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/config", timeout=10) as response:
            body = response.read()
            assert response.status == 200
        assert b"signpy-landmarks" in body  # the hidden transport field is configured
    finally:
        demo.close()


def test_stage_html_has_video_overlay_and_status() -> None:
    html = stage_html()
    assert 'id="signpy-video"' in html
    assert 'id="signpy-overlay"' in html
    assert 'id="signpy-status"' in html


def test_app_js_auto_starts_camera_and_feeds_the_hidden_field() -> None:
    assert "getUserMedia" in APP_JS
    assert "detectForVideo" in APP_JS
    assert "requestAnimationFrame" in APP_JS  # detection at video frame rate
    assert "DOMContentLoaded" in APP_JS  # auto-start on page load
    assert "signpy-landmarks" in APP_JS  # frames written into the hidden textbox
    assert "dispatchEvent" in APP_JS
    assert "'/api/predict'" not in APP_JS  # no custom server route anymore
    assert "signpy-panel" not in APP_JS  # the panel is a gradio output now
    assert "localStorage" not in APP_JS  # per-session state lives in gr.State


def test_cyberpunk_css_embeds_fonts_and_palette() -> None:
    css = cyberpunk_css()
    assert "@font-face" in css
    assert "Orbitron" in css and "SourceCodePro" in css
    assert "data:font/ttf;base64" in css
    for color in (PINK, NEON, BG_DARK):
        assert color in css
    assert "#signpy-stage" in css
    assert "scaleX(-1)" in css  # the stage mirror


def test_cyberpunk_theme_applies_the_palette() -> None:
    theme = cyberpunk_theme()
    assert theme.body_background_fill == BG_DARK
    assert theme.body_text_color == NEON
    assert theme.button_primary_background_fill == PINK


def test_header_and_footer_html() -> None:
    header = header_html()
    assert "SignPy" in header
    assert "<img" not in header  # no logo in the header
    footer = footer_html({"test_macro_top1": 0.75, "test_samples": 15})
    assert "0.750" in footer and "Wikimedia Commons" in footer
    assert "0.750" not in footer_html({})


def test_load_predictor_serves_a_local_artifact(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    model = MLPModel(hidden=8, epochs=2, batch_size=8, lr=1e-3, seed=0)
    sequences = [rng.normal(size=(4, 21, 3)) for _ in range(6)]
    model.fit(sequences, [0, 1, 2, 0, 1, 2])
    save_artifact(model, tmp_path / "artifact", {})

    predictor = load_predictor(tmp_path / "artifact")
    raw = rng.normal(size=(3, 21, 3))
    raw[:, 0, :] = 0.0  # wrist at the origin
    raw[:, 9, :] = (0.0, -1.0, 0.0)  # middle MCP: non-zero hand scale
    letter = predictor.predict(raw)

    assert letter in LETTERS
    normalized = np.array([normalize_hand_plain(frame) for frame in raw])
    assert letter == LETTERS[model.predict(normalized)]

    probabilities = predictor.probabilities(raw)
    assert probabilities.shape == (len(LETTERS),)
    assert probabilities.sum() == pytest.approx(1.0)
    assert (probabilities >= 0).all()


def test_load_predictor_serves_a_gru_motion_artifact(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    model = GRUMotionModel(hidden=8, epochs=2, batch_size=8, lr=1e-3, seed=0)
    sequences = [rng.normal(size=(4, 65)) for _ in range(6)]
    model.fit(sequences, [0, 1, 2, 0, 1, 2])
    save_artifact(model, tmp_path / "artifact", {})

    predictor = load_predictor(tmp_path / "artifact")
    raw = rng.normal(size=(3, 21, 3))
    raw[:, 0, :] = 0.0  # wrist at the origin
    raw[:, 9, :] = (0.0, -1.0, 0.0)  # middle MCP: non-zero hand scale
    letter = predictor.predict(raw)

    assert letter in LETTERS
    # The app must compute the same plain_motion features as during training.
    assert letter == LETTERS[model.predict(motion_features(raw))]

    # The GRU has no predict_proba: probabilities fall back to one-hot.
    probabilities = predictor.probabilities(raw)
    assert probabilities.sum() == pytest.approx(1.0)
    assert LETTERS[int(probabilities.argmax())] == letter


SERVER_ENV_VARS = (
    "SPACE_ID",
    "SIGNPY_HOST",
    "SIGNPY_PORT",
    "GRADIO_SERVER_NAME",
    "GRADIO_SERVER_PORT",
    "PORT",
)


def test_server_address_defaults_to_localhost(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in SERVER_ENV_VARS:
        monkeypatch.delenv(variable, raising=False)
    assert server_address() == ("127.0.0.1", 7860)


def test_server_address_binds_all_interfaces_on_hf_spaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for variable in SERVER_ENV_VARS:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("SPACE_ID", "vlemeur/signpy")
    assert server_address() == ("0.0.0.0", 7860)


def test_server_address_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in SERVER_ENV_VARS:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("SIGNPY_HOST", "0.0.0.0")
    monkeypatch.setenv("SIGNPY_PORT", "8000")
    assert server_address() == ("0.0.0.0", 8000)
    monkeypatch.delenv("SIGNPY_PORT", raising=False)
    monkeypatch.setenv("PORT", "8080")
    assert server_address() == ("0.0.0.0", 8080)


def test_server_address_honors_gradio_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """HF Spaces conveys the expected address through the GRADIO_SERVER_* vars."""
    for variable in SERVER_ENV_VARS:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("GRADIO_SERVER_NAME", "0.0.0.0")
    monkeypatch.setenv("GRADIO_SERVER_PORT", "7861")
    assert server_address() == ("0.0.0.0", 7861)


def test_space_files_are_consistent() -> None:
    """The HF Space card and entry point must match the packaged app."""
    root = Path(__file__).resolve().parent.parent
    card = (root / "space" / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---")
    frontmatter = card.split("---")[1]
    assert "sdk: gradio" in frontmatter
    assert 'python_version: "3.10"' in frontmatter  # ZeroGPU image is fixed at 3.10
    assert "app_file: app.py" in frontmatter
    requirements = (root / "space" / "requirements.txt").read_text(encoding="utf-8")
    assert "gradio==" in requirements
    assert "torch==2.13.0" in requirements  # newest version supported by ZeroGPU
    assert "numpy==2.2.6" in requirements  # newest 3.10-compatible
    assert "uvicorn==" not in requirements  # no custom server anymore
    assert "fastapi==" not in requirements
    entry = (root / "space" / "app.py").read_text(encoding="utf-8")
    assert "import signpy.app.zerogpu" in entry  # spaces imported before torch
    assert "demo = create_demo()" in entry  # module-level demo for the Spaces reloader
    assert "main(demo)" in entry


def _load_publish_module() -> Any:
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("space_publish", root / "space" / "publish.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_space_python_files_are_310_compatible() -> None:
    """Every uploaded file must parse with the Python 3.10 grammar.

    The Space's ZeroGPU image is fixed at Python 3.10 while ruff formats the
    repo for py314 and can emit 3.14-only syntax (e.g. PEP 758 unparenthesized
    multi-except). Local tests run on 3.14 and cannot see that, so parse every
    uploaded file with the 3.10 grammar explicitly. Raises SyntaxError with
    the offending file and line on failure.
    """
    root = Path(__file__).resolve().parent.parent
    for path in sorted((root / "signpy").rglob("*.py")):
        ast.parse(
            path.read_text(encoding="utf-8"),
            filename=str(path),
            feature_version=(3, 10),
        )


def test_space_assembly_contains_the_whole_app(tmp_path: Path) -> None:
    """The Space upload must be self-contained: entry point, card, deps, package."""
    publish = _load_publish_module()
    publish.assemble(tmp_path)
    files = publish.local_files(tmp_path)
    assert {"app.py", "README.md", "requirements.txt"} <= files
    assert "signpy/app/web.py" in files
    assert "signpy/static/lsf_alphabet/A.png" in files  # binary vignettes included
    assert "signpy/static/fonts/SourceCodePro-Regular.ttf" in files
    assert not any("__pycache__" in name or name.endswith(".pyc") for name in files)
