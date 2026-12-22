"""Serve the published recognition model inside the web app.

The predictor is downloaded from the Hugging Face Hub on first use and cached
by ``huggingface_hub`` afterwards. Set ``SIGNPY_MODEL_REPO`` to another repo id,
or to a local artifact directory (see ``signpy.bench.export``) for offline
development. The repo is expected to be public: no token is required.

Sklearn artifacts (``histgb``) are pickled estimators: only point this at
repos you trust.
"""

import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from huggingface_hub import snapshot_download

from signpy.bench.artifact import load_artifact
from signpy.bench.dataset import LETTERS, motion_features
from signpy.bench.models import MLPModel, Model
from signpy.landmarks.scoring import normalize_hand_plain

DEFAULT_REPO_ID = "vlemeur/signpy-mlp"
ENV_REPO = "SIGNPY_MODEL_REPO"
DOWNLOAD_PATTERNS = ["config.json", "model.*", "README.md"]


class PredictorLike(Protocol):
    """The predictor interface the web app needs (satisfied by ``Predictor``)."""

    @property
    def name(self) -> str: ...

    @property
    def metrics(self) -> dict[str, Any]: ...

    def probabilities(
        self, frames: np.ndarray, frame_weights: np.ndarray | None = None
    ) -> np.ndarray: ...


class Predictor:
    """A loaded recognition model: one letter prediction per captured clip."""

    def __init__(self, model: Model, config: dict[str, Any]) -> None:
        self._model = model
        self.config = config

    @property
    def name(self) -> str:
        """Return the model name recorded in the artifact config."""
        return str(self.config["model"])

    @property
    def metrics(self) -> dict[str, Any]:
        """Return the evaluation metrics recorded in the artifact config."""
        return dict(self.config.get("metrics", {}))

    def _features(self, frames: np.ndarray) -> np.ndarray:
        """Return the model-ready features of raw ``(n, 21, 3)`` capture frames.

        The feature contract comes from the artifact config (``plain`` or
        ``plain_motion``), so training and inference see identical inputs.
        """
        if self.config.get("features") == "plain_motion":
            return motion_features(frames)
        return np.array([normalize_hand_plain(frame) for frame in frames])

    def predict(self, frames: np.ndarray) -> str:
        """Predict the letter of raw ``(n_frames, 21, 3)`` capture frames."""
        return LETTERS[self._model.predict(self._features(frames))]

    def probabilities(
        self, frames: np.ndarray, frame_weights: np.ndarray | None = None
    ) -> np.ndarray:
        """Return the probability of each letter for raw capture frames.

        The result has shape ``(len(LETTERS),)``. Models without a
        ``predict_proba`` (e.g. the GRU) fall back to a one-hot vector on
        their prediction. ``frame_weights`` optionally reweights the per-frame
        average (recency weighting in the live app); models without per-frame
        probabilities ignore it.
        """
        features = self._features(frames)
        if isinstance(self._model, MLPModel):
            return np.asarray(self._model.predict_proba(features, frame_weights), dtype=float)
        probabilities = np.zeros(len(LETTERS))
        probabilities[self._model.predict(features)] = 1.0
        return probabilities


def load_predictor(source: str | Path | None = None) -> Predictor:
    """Load the predictor from a local artifact directory or the HF Hub.

    ``source`` defaults to ``SIGNPY_MODEL_REPO`` or ``DEFAULT_REPO_ID``. An
    existing local directory is read directly; anything else is treated as a
    Hub repo id and downloaded (cached) with ``snapshot_download``.
    """
    source = str(source or os.environ.get(ENV_REPO) or DEFAULT_REPO_ID)
    path = Path(source)
    if path.is_dir():
        model, config = load_artifact(path)
    else:
        local_dir = snapshot_download(source, allow_patterns=DOWNLOAD_PATTERNS)
        model, config = load_artifact(Path(local_dir))
    return Predictor(model, config)
