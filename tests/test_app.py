"""Tests for the Streamlit application (offline, mocked component and predictor)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import signpy.app.signstream as signstream
from signpy.app.model import load_predictor
from signpy.app.paths import PATH_LOGO, PATH_LSF_ALPHABET, PATH_SIGN_CAPTURE
from signpy.bench.artifact import save_artifact
from signpy.bench.dataset import LETTERS, motion_features
from signpy.bench.models import GRUMotionModel, MLPModel
from signpy.landmarks.scoring import normalize_hand_plain

PAGE = "from signpy.app.signstream import dactylology_page\ndactylology_page()"


def _fake_hand(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hand = rng.normal(size=(21, 3))
    hand[0] = (0.0, 0.0, 0.0)
    hand[9] = (0.0, -1.0, 0.0)
    return hand


def _live_payload(time_ms: int, hand: np.ndarray | None = None) -> dict:
    hands = []
    if hand is not None:
        hands = [
            {
                "handedness": "Right",
                "landmarks": [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in hand],
            }
        ]
    return {"status": "live", "frames": [{"timeMs": time_ms, "hands": hands}]}


class _FakePredictor:
    name = "mlp"
    metrics = {"test_macro_top1": 0.75, "test_samples": 15}

    def probabilities(self, frames: np.ndarray) -> np.ndarray:
        probs = np.full(len(LETTERS), 0.01)
        probs[1] = 0.6  # B
        probs[0] = 0.2  # A
        return probs / probs.sum()


def test_packaged_logo() -> None:
    with Image.open(PATH_LOGO) as logo:
        logo.verify()


def test_component_frontend_is_packaged() -> None:
    index_html = (PATH_SIGN_CAPTURE / "index.html").read_text()
    assert "tasks-vision@" in index_html
    assert "vision_bundle.mjs" in index_html
    assert "streamlit:componentReady" in index_html
    assert 'sendToStreamlit("streamlit:componentReady", { apiVersion: 1 })' in index_html
    assert "getUserMedia" in index_html


def test_lsf_alphabet_vignettes_are_packaged() -> None:
    """Every letter needs its target vignette, plus the credit file."""
    assert (PATH_LSF_ALPHABET / "CREDITS.md").is_file()
    for letter in LETTERS:
        assert (PATH_LSF_ALPHABET / f"{letter}.png").is_file(), letter


def test_dactylology_page_without_model(monkeypatch) -> None:
    def _unavailable() -> None:
        raise OSError("offline")

    monkeypatch.setattr(signstream, "_cached_predictor", _unavailable)
    app = AppTest.from_string(PAGE).run(timeout=30)
    assert not app.exception
    assert "unavailable" in app.warning[0].value


def test_dactylology_page_shows_empty_state_without_capture(monkeypatch) -> None:
    monkeypatch.setattr(signstream, "_cached_predictor", lambda: _FakePredictor())
    monkeypatch.setattr(signstream, "sign_capture", lambda key, **args: None)
    app = AppTest.from_string(PAGE).run(timeout=30)
    assert not app.exception
    assert "Show your hand" in app.info[0].value
    assert len(app.metric) == 0


def test_dactylology_page_recognizes_continuously(monkeypatch) -> None:
    monkeypatch.setattr(signstream, "_cached_predictor", lambda: _FakePredictor())
    state = {"payload": None}
    monkeypatch.setattr(signstream, "sign_capture", lambda key, **args: state["payload"])

    app = AppTest.from_string(PAGE)
    app.run(timeout=30)
    assert "Show your hand" in app.info[0].value

    # Three live frames with growing timestamps: the prediction appears.
    for time_ms in (100, 200, 300):
        state["payload"] = _live_payload(time_ms, _fake_hand())
        app.run(timeout=30)
    assert not app.exception
    assert app.metric[0].label == "Predicted letter"
    assert app.metric[0].value == "B"
    assert len(app.session_state["live_frames"]) == 3

    # A rerun carrying the same payload is deduplicated by timeMs: the window
    # does not grow and the prediction persists.
    app.run(timeout=30)
    assert not app.exception
    assert len(app.session_state["live_frames"]) == 3
    assert app.metric[0].value == "B"

    # A new frame extends the rolling window.
    state["payload"] = _live_payload(400, _fake_hand())
    app.run(timeout=30)
    assert len(app.session_state["live_frames"]) == 4

    # Three consecutive frames without a hand clear the window.
    for time_ms in (500, 600, 700):
        state["payload"] = _live_payload(time_ms)
        app.run(timeout=30)
    assert len(app.session_state["live_frames"]) == 0
    assert "Show your hand" in app.info[0].value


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
