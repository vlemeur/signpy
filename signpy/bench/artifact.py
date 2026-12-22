"""Save and load exported model artifacts (``config.json`` + weights file).

An artifact directory is self-describing: ``config.json`` carries the
architecture, the feature contract (``features``: ``plain`` or
``plain_motion``), the aggregation rule, the hyperparameters and the
evaluation metrics; the weights file holds the torch state dicts
(``model.pt``) or the pickled scikit-learn estimator (``model.joblib``).
Loading rebuilds the networks from the config, so no pickled custom class
crosses the wire for torch models.

Supported models: ``mlp``, ``gru``, ``gru_motion`` (torch) and ``histgb``
(scikit-learn). **Security note**: loading a ``model.joblib`` artifact
executes pickled code — only download sklearn artifacts from trusted repos.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import sklearn
import torch

from signpy.bench.dataset import LETTERS, NUM_CLASSES
from signpy.bench.models import (
    INPUT_SIZE,
    GRUModel,
    GRUMotionModel,
    MLPModel,
    Model,
    SklearnFrameModel,
    build_gru_nets,
    build_mlp_net,
)

FORMAT_VERSION = 1
CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.pt"
JOBLIB_WEIGHTS_NAME = "model.joblib"
SUPPORTED_MODELS = ("mlp", "gru", "gru_motion", "histgb")


def _features_of(model: Model) -> str:
    """Return the feature contract of ``model`` (``plain`` or ``plain_motion``)."""
    return "plain_motion" if model.name == "gru_motion" else "plain"


def save_artifact(model: Model, directory: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Write ``config.json`` and the weights file of a fitted model.

    ``metadata`` is merged into the config (hyperparameters, seed, metrics,
    training pool description). Only models listed in ``SUPPORTED_MODELS``
    are accepted. Returns the config.
    """
    config: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "model": model.name,
        "num_classes": NUM_CLASSES,
        "letters": list(LETTERS),
        "features": _features_of(model),
        **metadata,
    }
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(model, MLPModel) and model.net is not None:
        config.update(
            framework="pytorch",
            weights_file=WEIGHTS_NAME,
            aggregation="majority_vote",
            hidden=model.hidden,
            input_size=INPUT_SIZE,
        )
        torch.save(model.net.state_dict(), directory / WEIGHTS_NAME)
    elif isinstance(model, GRUModel) and model.rnn is not None and model.head is not None:
        config.update(
            framework="pytorch",
            weights_file=WEIGHTS_NAME,
            aggregation="last_hidden",
            hidden=model.hidden,
            input_size=model.input_size,
        )
        torch.save(
            {"rnn": model.rnn.state_dict(), "head": model.head.state_dict()},
            directory / WEIGHTS_NAME,
        )
    elif isinstance(model, SklearnFrameModel) and model.name == "histgb":
        config.update(
            framework="sklearn",
            weights_file=JOBLIB_WEIGHTS_NAME,
            aggregation="majority_vote",
            sklearn_version=sklearn.__version__,
        )
        joblib.dump(model.estimator, directory / JOBLIB_WEIGHTS_NAME)
    else:
        supported = ", ".join(SUPPORTED_MODELS)
        msg = f"No artifact format for model {model.name!r} yet (supported: {supported})."
        raise ValueError(msg)
    (directory / CONFIG_NAME).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def load_artifact(directory: Path) -> tuple[Model, dict[str, Any]]:
    """Load a fitted model and its config from an artifact directory.

    Sklearn artifacts are pickled estimators: only load them from trusted
    sources (see the module docstring).
    """
    config = json.loads((directory / CONFIG_NAME).read_text(encoding="utf-8"))
    name = str(config.get("model"))
    if name not in SUPPORTED_MODELS:
        msg = f"Unsupported artifact model {name!r} in {directory}."
        raise ValueError(msg)
    weights = directory / str(config.get("weights_file", WEIGHTS_NAME))
    framework = config.get("framework")
    if framework == "pytorch" and name == "mlp":
        mlp = MLPModel(hidden=int(config["hidden"]))
        mlp.net = build_mlp_net(mlp.hidden)
        mlp.net.load_state_dict(torch.load(weights, weights_only=True))
        model: Model = mlp
    elif framework == "pytorch":
        cls = GRUMotionModel if name == "gru_motion" else GRUModel
        gru = cls(hidden=int(config["hidden"]))
        rnn, head = build_gru_nets(int(config["input_size"]), gru.hidden)
        state = torch.load(weights, weights_only=True)
        rnn.load_state_dict(state["rnn"])
        head.load_state_dict(state["head"])
        gru.rnn, gru.head = rnn, head
        model = gru
    elif framework == "sklearn":
        model = SklearnFrameModel(name, joblib.load(weights))
    else:
        msg = f"Unsupported artifact framework {framework!r} in {directory}."
        raise ValueError(msg)
    return model, config
