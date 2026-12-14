"""Tests for the M0-M3 benchmark models."""

import numpy as np
import pytest

from signpy.bench.dataset import LETTERS
from signpy.bench.models import (
    INPUT_SIZE,
    MODEL_NAMES,
    ChanceModel,
    GRUModel,
    MLPModel,
    NearestReferenceModel,
    build_model,
)
from signpy.bench.synth import letter_prototypes
from signpy.landmarks.scoring import normalize_frames


def _sequences(n: int = 26, frames: int = 8, seed: int = 0) -> tuple[list[np.ndarray], list[int]]:
    rng = np.random.default_rng(seed)
    prototypes = letter_prototypes(seed=1)
    sequences, labels = [], []
    for index in range(n):
        letter = LETTERS[index % len(LETTERS)]
        base = prototypes[letter] + rng.normal(size=(21, 3)) * 0.02
        seq = normalize_frames([base + rng.normal(size=(21, 3)) * 0.01 for _ in range(frames)])
        sequences.append(seq)
        labels.append(index % len(LETTERS))
    return sequences, labels


def test_build_model_names() -> None:
    for name in MODEL_NAMES:
        model = build_model(name, seed=0, epochs=1, hidden=4, batch_size=4)
        assert model.name == name
    with pytest.raises(ValueError, match="M4"):
        build_model("M4")
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("M9")


def test_chance_model_is_deterministic_per_seed() -> None:
    sequences, _ = _sequences()
    first = ChanceModel(seed=42)
    second = ChanceModel(seed=42)
    votes = [first.predict(sequences[0]) for _ in range(5)]
    assert votes == [second.predict(sequences[0]) for _ in range(5)]
    assert all(0 <= vote < 26 for vote in votes)
    first.fit([], [])


def test_nearest_reference_recovers_prototypes() -> None:
    sequences, labels = _sequences()
    model = NearestReferenceModel()
    model.fit(sequences, labels)
    assert model.prototypes is not None
    assert model.prototypes.shape == (26, INPUT_SIZE)
    correct = sum(model.predict(seq) == label for seq, label in zip(sequences, labels, strict=True))
    assert correct / len(sequences) > 0.9


def test_mlp_learns_above_chance_on_synthetic_data() -> None:
    sequences, labels = _sequences()
    model = MLPModel(hidden=32, epochs=15, batch_size=16, seed=0)
    model.fit(sequences, labels)
    correct = sum(model.predict(seq) == label for seq, label in zip(sequences, labels, strict=True))
    assert correct / len(sequences) > 1.0 / 26 + 0.3


def test_gru_gradient_check_finite_differences() -> None:
    rng = np.random.default_rng(0)
    model = GRUModel(hidden=3, seed=0)
    sequence = rng.normal(size=(4, 21, 3))
    label = 5
    _, analytic = model._loss_and_grads(sequence, label)
    eps = 1e-5
    checked = 0
    for key, param in model.params.items():
        flat_indexes = rng.choice(param.size, size=min(3, param.size), replace=False)
        for flat in flat_indexes:
            original = param.flat[flat]
            param.flat[flat] = original + eps
            loss_up, _ = model._loss_and_grads(sequence, label)
            param.flat[flat] = original - eps
            loss_down, _ = model._loss_and_grads(sequence, label)
            param.flat[flat] = original
            numeric = (loss_up - loss_down) / (2 * eps)
            assert np.isclose(analytic[key].flat[flat], numeric, rtol=1e-4, atol=1e-6), key
            checked += 1
    assert checked > 10


def test_gru_learns_above_chance_on_synthetic_data() -> None:
    sequences, labels = _sequences(n=52, frames=10)
    model = GRUModel(hidden=16, epochs=8, batch_size=8, seed=0)
    model.fit(sequences, labels)
    correct = sum(model.predict(seq) == label for seq, label in zip(sequences, labels, strict=True))
    assert correct / len(sequences) > 1.0 / 26 + 0.2


def test_gru_handles_moving_letters() -> None:
    """A drifting sequence of a J prototype must not collapse onto a static letter."""
    rng = np.random.default_rng(3)
    prototypes = letter_prototypes(seed=1)
    j_base = prototypes["J"]
    drift = np.linspace(0.0, 0.5, 12)[:, None, None] * np.array([1.0, 1.0, 0.0])
    moving = normalize_frames(
        [j_base + drift[i] + rng.normal(size=(21, 3)) * 0.01 for i in range(12)]
    )
    static = normalize_frames([j_base + rng.normal(size=(21, 3)) * 0.01 for _ in range(12)])
    sequences = [moving, static] + _sequences(n=26, frames=6)[0]
    labels = [LETTERS.index("J"), LETTERS.index("J")] + _sequences(n=26, frames=6)[1]
    model = GRUModel(hidden=16, epochs=10, batch_size=4, seed=0)
    model.fit(sequences, labels)
    assert model.predict(moving) == LETTERS.index("J")
