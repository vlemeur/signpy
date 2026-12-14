"""Benchmark models for the LSF fingerspelling (dactylologie) alphabet.

M0 chance, M1 nearest-reference, M2 MLP on a single frame, M3 GRU over the
video sequence (handles the moving letters J and Z). Everything is pure
numpy so the test suite stays offline and fast; no heavy dependency enters
the lock. M4 (CTC over spelled words) is deliberately not implemented here:
it is gated on the single test scoring of M0-M3.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from signpy.bench.dataset import NUM_CLASSES
from signpy.landmarks.scoring import HAND_LANDMARKS

INPUT_SIZE = HAND_LANDMARKS * 3
MODEL_NAMES = ("M0", "M1", "M2", "M3")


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


class _Adam:
    """Adam optimizer over a dict of parameter arrays."""

    def __init__(self, params: dict[str, np.ndarray], lr: float = 1e-3, seed: int = 0) -> None:
        self.lr = lr
        self.beta1, self.beta2, self.eps = 0.9, 0.999, 1e-8
        self.t = 0
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}
        self.params = params

    def step(self, grads: dict[str, np.ndarray]) -> None:
        """Apply one Adam update to every parameter."""
        self.t += 1
        for key, grad in grads.items():
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grad**2
            m_hat = self.m[key] / (1 - self.beta1**self.t)
            v_hat = self.v[key] / (1 - self.beta2**self.t)
            self.params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


class ChanceModel:
    """M0: uniform random letter, fixed seed."""

    name = "M0"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        return None

    def predict(self, sequence: np.ndarray) -> int:
        return int(self.rng.integers(NUM_CLASSES))


class NearestReferenceModel:
    """M1: nearest per-letter prototype (mean normalized hand), majority vote."""

    name = "M1"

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
    """M2: one hidden ReLU layer over a single frame, softmax over 26 letters."""

    name = "M2"

    def __init__(
        self,
        hidden: int = 64,
        epochs: int = 40,
        batch_size: int = 32,
        lr: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(INPUT_SIZE)
        self.params = {
            "W1": self.rng.normal(size=(INPUT_SIZE, hidden)) * scale,
            "b1": np.zeros(hidden),
            "W2": self.rng.normal(size=(hidden, NUM_CLASSES)) * np.sqrt(1.0 / hidden),
            "b2": np.zeros(NUM_CLASSES),
        }

    def _forward(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden_pre = batch @ self.params["W1"] + self.params["b1"]
        hidden_act = np.maximum(hidden_pre, 0.0)
        logits = hidden_act @ self.params["W2"] + self.params["b2"]
        return hidden_act, logits

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        frames = np.array([flatten(frame) for sequence in sequences for frame in sequence])
        targets = np.array(
            [label for sequence, label in zip(sequences, labels, strict=True) for _ in sequence]
        )
        optimizer = _Adam(self.params, lr=self.lr)
        for _ in range(self.epochs):
            order = self.rng.permutation(len(frames))
            for start in range(0, len(frames), self.batch_size):
                batch_index = order[start : start + self.batch_size]
                batch, target = frames[batch_index], targets[batch_index]
                hidden_act, logits = self._forward(batch)
                probs = _softmax(logits)
                probs[np.arange(len(target)), target] -= 1.0
                probs /= len(target)
                grads = {
                    "W2": hidden_act.T @ probs,
                    "b2": probs.sum(axis=0),
                    "W1": batch.T @ (probs @ self.params["W2"].T * (hidden_act > 0)),
                    "b1": (probs @ self.params["W2"].T * (hidden_act > 0)).sum(axis=0),
                }
                optimizer.step(grads)

    def _predict_frame(self, frame: np.ndarray) -> int:
        _, logits = self._forward(flatten(frame)[None, :])
        return int(logits.argmax())

    def predict(self, sequence: np.ndarray) -> int:
        return _majority_vote([self._predict_frame(frame) for frame in sequence])


class GRUModel:
    """M3: GRU over the normalized frames of a video, softmax on the last state.

    The temporal recurrence is what lets the model separate the moving
    letters J and Z from static look-alikes.
    """

    name = "M3"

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
        self.rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(INPUT_SIZE)
        self.params = {
            "Wz": self.rng.normal(size=(INPUT_SIZE, hidden)) * scale,
            "Uz": self.rng.normal(size=(hidden, hidden)) * np.sqrt(1.0 / hidden),
            "bz": np.zeros(hidden),
            "Wr": self.rng.normal(size=(INPUT_SIZE, hidden)) * scale,
            "Ur": self.rng.normal(size=(hidden, hidden)) * np.sqrt(1.0 / hidden),
            "br": np.zeros(hidden),
            "Wn": self.rng.normal(size=(INPUT_SIZE, hidden)) * scale,
            "Un": self.rng.normal(size=(hidden, hidden)) * np.sqrt(1.0 / hidden),
            "bn": np.zeros(hidden),
            "Why": self.rng.normal(size=(hidden, NUM_CLASSES)) * np.sqrt(1.0 / hidden),
            "by": np.zeros(NUM_CLASSES),
        }

    def _forward(self, sequence: np.ndarray) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        """Run the GRU over ``sequence`` and cache every gate activation."""
        p = self.params
        h = np.zeros(self.hidden)
        cache: list[dict[str, np.ndarray]] = []
        for frame in sequence:
            x = flatten(frame)
            z = 1.0 / (1.0 + np.exp(-(x @ p["Wz"] + h @ p["Uz"] + p["bz"])))
            r = 1.0 / (1.0 + np.exp(-(x @ p["Wr"] + h @ p["Ur"] + p["br"])))
            rh = r * h
            n = np.tanh(x @ p["Wn"] + rh @ p["Un"] + p["bn"])
            h_new = (1.0 - z) * h + z * n
            cache.append({"x": x, "h_prev": h, "z": z, "r": r, "n": n})
            h = h_new
        return h, cache

    def _loss_and_grads(
        self, sequence: np.ndarray, label: int
    ) -> tuple[float, dict[str, np.ndarray]]:
        p = self.params
        h_last, cache = self._forward(sequence)
        logits = h_last @ p["Why"] + p["by"]
        probs = _softmax(logits[None, :])[0]
        loss = -float(np.log(probs[label] + 1e-12))
        dlogits = probs.copy()
        dlogits[label] -= 1.0
        grads: dict[str, np.ndarray] = {
            "Why": np.outer(h_last, dlogits),
            "by": dlogits,
        }
        dh = p["Why"] @ dlogits
        for step in reversed(cache):
            x, h_prev, z, r, n = step["x"], step["h_prev"], step["z"], step["r"], step["n"]
            dn = dh * z
            dh_prev = dh * (1.0 - z)
            dz = dh * (n - h_prev)
            dn_pre = dn * (1.0 - n**2)
            grads.setdefault("Wn", np.zeros_like(p["Wn"]))
            grads.setdefault("Un", np.zeros_like(p["Un"]))
            grads.setdefault("bn", np.zeros_like(p["bn"]))
            grads["Wn"] += np.outer(x, dn_pre)
            grads["Un"] += np.outer(r * h_prev, dn_pre)
            grads["bn"] += dn_pre
            drh = p["Un"] @ dn_pre
            dr = drh * h_prev
            dh_prev += drh * r
            dr_pre = dr * r * (1.0 - r)
            grads.setdefault("Wr", np.zeros_like(p["Wr"]))
            grads["Wr"] += np.outer(x, dr_pre)
            grads.setdefault("Ur", np.zeros_like(p["Ur"]))
            grads["Ur"] += np.outer(h_prev, dr_pre)
            grads.setdefault("br", np.zeros_like(p["br"]))
            grads["br"] += dr_pre
            dh_prev += p["Ur"] @ dr_pre
            dz_pre = dz * z * (1.0 - z)
            grads.setdefault("Wz", np.zeros_like(p["Wz"]))
            grads.setdefault("Uz", np.zeros_like(p["Uz"]))
            grads.setdefault("bz", np.zeros_like(p["bz"]))
            grads["Wz"] += np.outer(x, dz_pre)
            grads["Uz"] += np.outer(h_prev, dz_pre)
            grads["bz"] += dz_pre
            dh = dh_prev + p["Uz"] @ dz_pre
        return loss, grads

    def fit(self, sequences: list[np.ndarray], labels: list[int]) -> None:
        optimizer = _Adam(self.params, lr=self.lr)
        for _ in range(self.epochs):
            order = self.rng.permutation(len(sequences))
            for start in range(0, len(sequences), self.batch_size):
                grads: dict[str, np.ndarray] = {}
                for index in order[start : start + self.batch_size]:
                    _, sample_grads = self._loss_and_grads(sequences[index], labels[index])
                    for key, value in sample_grads.items():
                        grads[key] = grads.get(key, 0.0) + value
                scale = len(order[start : start + self.batch_size])
                optimizer.step({key: value / scale for key, value in grads.items()})

    def predict(self, sequence: np.ndarray) -> int:
        h_last, _ = self._forward(sequence)
        return int((h_last @ self.params["Why"] + self.params["by"]).argmax())


def build_model(name: str, seed: int = 0, **hyperparameters: int) -> Model:
    """Return a benchmark model by name.

    M4 (CTC over spelled words) is gated on the single test scoring of
    M0-M3 and is intentionally not available here.
    """
    if name == "M0":
        return ChanceModel(seed=seed)
    if name == "M1":
        return NearestReferenceModel()
    if name == "M2":
        return MLPModel(seed=seed, **hyperparameters)
    if name == "M3":
        return GRUModel(seed=seed, **hyperparameters)
    msg = (
        f"Unknown model {name!r}. M4 (CTC) is gated on the M0-M3 test scoring "
        "and is not implemented."
    )
    raise ValueError(msg)
