"""Benchmark approaches for the LSF fingerspelling (dactylologie) alphabet.

Four explicitly named approaches:
- ``chance``: uniform random letter (baseline);
- ``prototype``: per-letter mean prototype, nearest neighbor, majority vote
  over the chunk;
- ``mlp``: PyTorch MLP (``nn.Sequential``) on a single frame, majority vote;
- ``gru``: PyTorch GRU (``nn.GRU`` + linear head) over the whole chunk —
  handles the moving letters J and Z.

``mlp`` and ``gru`` need the optional ``torch`` extra
(``uv run --locked --extra torch ...``) and import torch lazily, so
``chance``/``prototype`` and the offline test suite work without it. The CTC
approach (spelled words) is deliberately not shipped here: it is gated on the
single test scoring of the four approaches above.
"""

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from signpy.bench.dataset import NUM_CLASSES
from signpy.landmarks.scoring import HAND_LANDMARKS

INPUT_SIZE = HAND_LANDMARKS * 3
MODEL_NAMES = ("chance", "prototype", "mlp", "gru")


def _require_torch() -> Any:
    """Import torch lazily so chance/prototype and the offline test suite work
    without the extra."""
    try:
        import torch  # ty: ignore[import-not-found]
    except ImportError as error:
        msg = "mlp/gru need PyTorch. Run with the torch extra: `uv run --locked --extra torch ...`."
        raise ImportError(msg) from error
    return torch


class Model(Protocol):
    """A benchmark model: fit on train sequences, predict one letter per sequence."""

    name: str

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None: ...

    def predict(self, sequence: np.ndarray) -> int: ...


def flatten(frame: np.ndarray) -> np.ndarray:
    """Return the 63-dim feature vector of one normalized frame."""
    return np.asarray(frame, dtype=float).reshape(-1)


def _majority_vote(votes: Sequence[int]) -> int:
    """Return the most frequent predicted letter (ties break to the lowest index)."""
    if not votes:
        msg = "Cannot vote on an empty sequence."
        raise ValueError(msg)
    return int(np.bincount(np.asarray(votes), minlength=NUM_CLASSES).argmax())


class ChanceModel:
    """chance: uniform random letter, fixed seed."""

    name = "chance"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        return None

    def predict(self, sequence: np.ndarray) -> int:
        return int(self.rng.integers(NUM_CLASSES))


class NearestReferenceModel:
    """prototype: per-letter mean prototype (normalized hand), majority vote."""

    name = "prototype"

    def __init__(self) -> None:
        self.prototypes: np.ndarray | None = None

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        sums = np.zeros((NUM_CLASSES, INPUT_SIZE))
        counts = np.zeros(NUM_CLASSES)
        for sequence, label in zip(sequences, labels, strict=True):
            for frame in sequence:
                sums[label] += flatten(frame)
                counts[label] += 1
        self.prototypes = np.divide(
            sums, counts[:, None], out=np.zeros_like(sums), where=counts[:, None] > 0
        )

    def _predict_frame(self, frame: np.ndarray) -> int:
        assert self.prototypes is not None
        distances = np.linalg.norm(self.prototypes - flatten(frame), axis=1)
        return int(distances.argmin())

    def predict(self, sequence: np.ndarray) -> int:
        return _majority_vote([self._predict_frame(frame) for frame in sequence])


class MLPModel:
    """mlp: PyTorch MLP (``nn.Sequential``) on a single frame, majority vote."""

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

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        torch = _require_torch()
        torch.manual_seed(self.seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(INPUT_SIZE, self.hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden, NUM_CLASSES),
        )
        frames = torch.tensor(
            np.array([flatten(frame) for sequence in sequences for frame in sequence]),
            dtype=torch.float32,
        )
        targets = torch.tensor(
            [label for sequence, label in zip(sequences, labels, strict=True) for _ in sequence],
            dtype=torch.long,
        )
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            order = torch.randperm(len(frames), generator=generator)
            for start in range(0, len(frames), self.batch_size):
                batch = order[start : start + self.batch_size]
                loss = loss_fn(net(frames[batch]), targets[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.net = net

    def _predict_frame(self, frame: np.ndarray) -> int:
        torch = _require_torch()
        assert self.net is not None
        with torch.no_grad():
            logits = self.net(torch.tensor(flatten(frame)[None, :], dtype=torch.float32))
        return int(logits.argmax(dim=1)[0])

    def predict(self, sequence: np.ndarray) -> int:
        return _majority_vote([self._predict_frame(frame) for frame in sequence])


class GRUModel:
    """gru: PyTorch GRU (``nn.GRU``) over the chunk, linear head on the last hidden state.

    The temporal recurrence is what separates the moving letters J and Z from
    static look-alikes.
    """

    name = "gru"

    def __init__(
        self,
        hidden: int = 32,
        epochs: int = 30,
        batch_size: int = 8,
        lr: float = 2e-3,
        seed: int = 0,
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.rnn: Any = None
        self.head: Any = None

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        torch = _require_torch()
        torch.manual_seed(self.seed)
        rnn = torch.nn.GRU(INPUT_SIZE, self.hidden, batch_first=True)
        head = torch.nn.Linear(self.hidden, NUM_CLASSES)
        optimizer = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), lr=self.lr)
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
        torch = _require_torch()
        assert self.rnn is not None and self.head is not None
        with torch.no_grad():
            batch = torch.tensor(
                np.array([flatten(frame) for frame in sequence])[None, :], dtype=torch.float32
            )
            _, h_n = self.rnn(batch)
            logits = self.head(h_n[-1])
        return int(logits.argmax())


def build_model(name: str, seed: int = 0, **hyperparameters: int) -> Model:
    """Return a benchmark approach by name.

    The CTC approach (spelled words) is gated on the single test scoring of the
    four approaches above and is intentionally not available here.
    """
    if name == "chance":
        return ChanceModel(seed=seed)
    if name == "prototype":
        return NearestReferenceModel()
    if name == "mlp":
        return MLPModel(seed=seed, **hyperparameters)
    if name == "gru":
        return GRUModel(seed=seed, **hyperparameters)
    msg = (
        f"Unknown approach {name!r}. The CTC approach (spelled words) is gated on "
        "the test scoring of the four approaches above and is not implemented."
    )
    raise ValueError(msg)
