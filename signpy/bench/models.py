"""Benchmark models for the LSF fingerspelling (dactylologie) alphabet.

Eight explicitly named approaches:

- ``chance``: uniform random letter, fixed seed (floor baseline);
- ``prototype``: per-letter mean prototype, nearest centroid (numpy);
- ``logreg``: scikit-learn ``LogisticRegression``;
- ``randomforest``: scikit-learn ``RandomForestClassifier``;
- ``histgb``: scikit-learn ``HistGradientBoostingClassifier``;
- ``mlp``: PyTorch MLP;
- ``gru``: PyTorch GRU over the whole clip;
- ``gru_motion``: PyTorch GRU over hand shapes and wrist trajectory.

Every model but ``gru`` and ``gru_motion`` classifies frames independently and
aggregates the frame predictions by majority vote over the clip, so the
static/temporal comparison is honest: only the recurrent models see the frame
order. ``gru_motion`` also receives the wrist trajectory that ``plain()``
removes, which is what separates the moving letters J and Z from static
look-alikes.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from signpy.bench.dataset import NUM_CLASSES
from signpy.landmarks.scoring import HAND_LANDMARKS

INPUT_SIZE = HAND_LANDMARKS * 3
MODEL_NAMES = (
    "chance",
    "prototype",
    "logreg",
    "randomforest",
    "histgb",
    "mlp",
    "gru",
    "gru_motion",
)


class Model(ABC):
    """A benchmark model: fit on train sequences, predict one letter per sequence."""

    name: str

    @abstractmethod
    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        """Fit on normalized training sequences, one label per sequence."""

    @abstractmethod
    def predict(self, sequence: np.ndarray) -> int:
        """Predict the letter of one normalized sequence, shape ``(n, 21, 3)``."""


def flatten(frame: np.ndarray) -> np.ndarray:
    """Return the 63-dim feature vector of one normalized frame."""
    return np.asarray(frame, dtype=float).reshape(-1)


def _majority_vote(votes: Sequence[int]) -> int:
    """Return the most frequent predicted letter (ties break to the lowest index)."""
    if not votes:
        msg = "Cannot vote on an empty sequence."
        raise ValueError(msg)
    return int(np.bincount(np.asarray(votes), minlength=NUM_CLASSES).argmax())


class FrameModel(Model):
    """Base for models that classify frames independently, then majority vote."""

    @abstractmethod
    def _fit_frames(self, frames: np.ndarray, targets: np.ndarray) -> None:
        """Fit on flattened frames, shape ``(n_frames, 63)``."""

    @abstractmethod
    def _predict_frame(self, features: np.ndarray) -> int:
        """Predict the letter of one flattened frame, shape ``(63,)``."""

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        frames = np.array([flatten(frame) for sequence in sequences for frame in sequence])
        targets = np.array(
            [label for sequence, label in zip(sequences, labels, strict=True) for _ in sequence]
        )
        self._fit_frames(frames, targets)

    def predict(self, sequence: np.ndarray) -> int:
        return _majority_vote([self._predict_frame(flatten(frame)) for frame in sequence])


class ChanceModel(Model):
    """chance: uniform random letter, fixed seed."""

    name = "chance"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        return None

    def predict(self, sequence: np.ndarray) -> int:
        return int(self.rng.integers(NUM_CLASSES))


class PrototypeModel(FrameModel):
    """prototype: per-letter mean prototype, nearest centroid, majority vote."""

    name = "prototype"

    def __init__(self) -> None:
        self.prototypes: np.ndarray | None = None

    def _fit_frames(self, frames: np.ndarray, targets: np.ndarray) -> None:
        sums = np.zeros((NUM_CLASSES, INPUT_SIZE))
        counts = np.zeros(NUM_CLASSES)
        np.add.at(sums, targets, frames)
        np.add.at(counts, targets, 1)
        self.prototypes = np.divide(
            sums, counts[:, None], out=np.zeros_like(sums), where=counts[:, None] > 0
        )

    def _predict_frame(self, features: np.ndarray) -> int:
        assert self.prototypes is not None
        distances = np.linalg.norm(self.prototypes - features, axis=1)
        return int(distances.argmin())


class SklearnFrameModel(FrameModel):
    """A frame classifier backed by a scikit-learn estimator, majority vote."""

    def __init__(self, name: str, estimator: Any) -> None:
        self.name = name
        self.estimator = estimator

    def _fit_frames(self, frames: np.ndarray, targets: np.ndarray) -> None:
        self.estimator.fit(frames, targets)

    def _predict_frame(self, features: np.ndarray) -> int:
        return int(self.estimator.predict(features[None, :])[0])


def build_mlp_net(hidden: int) -> torch.nn.Sequential:
    """Return the mlp architecture: 63 inputs, one hidden ReLU layer, 26 logits.

    Single source of truth for the architecture, shared by training
    (:class:`MLPModel`) and artifact loading (:mod:`signpy.bench.artifact`).
    """
    return torch.nn.Sequential(
        torch.nn.Linear(INPUT_SIZE, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, NUM_CLASSES),
    )


class MLPModel(FrameModel):
    """mlp: PyTorch MLP on a single frame, majority vote over the clip."""

    name = "mlp"

    def __init__(
        self,
        hidden: int = 128,
        epochs: int = 60,
        batch_size: int = 32,
        lr: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.net: Any = None

    def _fit_frames(self, frames: np.ndarray, targets: np.ndarray) -> None:
        torch.manual_seed(self.seed)
        net = build_mlp_net(self.hidden)
        x = torch.tensor(frames, dtype=torch.float32)
        y = torch.tensor(targets, dtype=torch.long)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            order = torch.randperm(len(x), generator=generator)
            for start in range(0, len(x), self.batch_size):
                batch = order[start : start + self.batch_size]
                loss = loss_fn(net(x[batch]), y[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.net = net

    def _predict_frame(self, features: np.ndarray) -> int:
        assert self.net is not None
        with torch.no_grad():
            logits = self.net(torch.tensor(features[None, :], dtype=torch.float32))
        return int(logits.argmax(dim=1)[0])

    def predict_proba(
        self, sequence: np.ndarray, frame_weights: np.ndarray | None = None
    ) -> np.ndarray:
        """Return the mean softmax probability of each letter over the clip's frames.

        The result has shape ``(NUM_CLASSES,)``. Unlike :meth:`predict`, which
        majority-votes the per-frame argmax, this averages the per-frame
        probabilities — used by the app to display the top candidate letters.
        ``frame_weights`` optionally reweights the per-frame average (the live
        app passes exponential recency weights so recent frames dominate);
        the default ``None`` keeps the uniform mean used by the benchmark.
        """
        assert self.net is not None
        if frame_weights is not None and len(frame_weights) != len(sequence):
            msg = f"Expected {len(sequence)} frame weights, got {len(frame_weights)}."
            raise ValueError(msg)
        with torch.no_grad():
            frames = np.array([flatten(frame) for frame in sequence])
            logits = self.net(torch.tensor(frames, dtype=torch.float32))
            probabilities = torch.softmax(logits, dim=1)
            if frame_weights is None:
                return probabilities.mean(dim=0).numpy()
            weights = torch.tensor(np.asarray(frame_weights), dtype=torch.float32)
            weighted = (probabilities * weights[:, None]).sum(dim=0) / weights.sum()
            return weighted.numpy()


def build_gru_nets(input_size: int, hidden: int) -> tuple[torch.nn.GRU, torch.nn.Linear]:
    """Return the GRU encoder and its linear head (single source of truth).

    Shared by training (:class:`GRUModel`) and artifact loading
    (:mod:`signpy.bench.artifact`).
    """
    return (
        torch.nn.GRU(input_size, hidden, batch_first=True),
        torch.nn.Linear(hidden, NUM_CLASSES),
    )


class GRUModel(Model):
    """gru: PyTorch GRU over the whole clip, linear head on the last hidden state.

    The recurrence sees the frame order. ``gru_motion`` subclasses this model
    with additional wrist-trajectory input features.
    """

    name = "gru"
    input_size = INPUT_SIZE

    def __init__(
        self,
        hidden: int = 32,
        epochs: int = 30,
        batch_size: int = 8,
        lr: float = 2e-3,
        seed: int = 0,
        weight_decay: float = 0.0,
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.weight_decay = weight_decay
        self.rnn: Any = None
        self.head: Any = None

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        torch.manual_seed(self.seed)
        rnn, head = build_gru_nets(self.input_size, self.hidden)
        optimizer = torch.optim.Adam(
            list(rnn.parameters()) + list(head.parameters()),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        loss_fn = torch.nn.CrossEntropyLoss()
        arrays = [np.array([flatten(frame) for frame in sequence]) for sequence in sequences]
        targets = torch.tensor(labels, dtype=torch.long)
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            order = torch.randperm(len(arrays), generator=generator).tolist()
            for start in range(0, len(arrays), self.batch_size):
                batch_index = order[start : start + self.batch_size]
                lengths = torch.tensor([len(arrays[i]) for i in batch_index], dtype=torch.long)
                padded = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(arrays[i], dtype=torch.float32) for i in batch_index],
                    batch_first=True,
                )
                packed = torch.nn.utils.rnn.pack_padded_sequence(
                    padded, lengths, batch_first=True, enforce_sorted=False
                )
                _, h_n = rnn(packed)
                loss = loss_fn(head(h_n[-1]), targets[batch_index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.rnn = rnn
        self.head = head

    def predict(self, sequence: np.ndarray) -> int:
        assert self.rnn is not None and self.head is not None
        with torch.no_grad():
            batch = torch.tensor(
                np.array([flatten(frame) for frame in sequence])[None, :], dtype=torch.float32
            )
            _, h_n = self.rnn(batch)
            logits = self.head(h_n[-1])
        return int(logits.argmax())


class GRUMotionModel(GRUModel):
    """gru_motion: GRU over 63 hand-shape features plus 2D wrist trajectory."""

    name = "gru_motion"
    input_size = INPUT_SIZE + 2


def build_model(name: str, seed: int = 0, **hyperparameters: Any) -> Model:
    """Return a benchmark model by name (see ``MODEL_NAMES``).

    ``hyperparameters`` are forwarded to the underlying estimator (scikit-learn
    constructor or torch model constructor).
    """
    if name == "chance":
        return ChanceModel(seed=seed)
    if name == "prototype":
        return PrototypeModel()
    if name == "logreg":
        estimator = LogisticRegression(max_iter=1000, random_state=seed, **hyperparameters)
        return SklearnFrameModel(name, estimator)
    if name == "randomforest":
        estimator = RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=-1, **hyperparameters
        )
        return SklearnFrameModel(name, estimator)
    if name == "histgb":
        # early_stopping=False: keep every training frame for fitting, the
        # validation split is the signer-level one, not an internal fraction.
        estimator = HistGradientBoostingClassifier(
            random_state=seed, early_stopping=False, **hyperparameters
        )
        return SklearnFrameModel(name, estimator)
    if name == "mlp":
        return MLPModel(seed=seed, **hyperparameters)
    if name == "gru":
        return GRUModel(seed=seed, **hyperparameters)
    if name == "gru_motion":
        return GRUMotionModel(seed=seed, **hyperparameters)
    msg = f"Unknown model {name!r}. Expected one of {MODEL_NAMES}."
    raise ValueError(msg)
