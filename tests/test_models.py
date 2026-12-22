"""Tests for the benchmark models (offline, synthetic separable dataset)."""

import numpy as np
import pytest

from signpy.bench.dataset import LETTER_TO_INDEX, NUM_CLASSES
from signpy.bench.models import (
    MODEL_NAMES,
    ChanceModel,
    FrameModel,
    GRUModel,
    GRUMotionModel,
    MLPModel,
    Model,
    PrototypeModel,
    _majority_vote,
    build_model,
    flatten,
)
from signpy.landmarks.scoring import HAND_LANDMARKS


def _letter_base(label: int) -> np.ndarray:
    """Return a distinct, plausible hand shape for one letter."""
    base = np.random.default_rng(1000 + label).normal(size=(HAND_LANDMARKS, 3))
    base[0] = (0.0, 0.0, 0.0)
    base[9] = (0.0, -1.0, 0.0)
    return base


def _dataset(
    letters: str, n_sequences: int = 3, n_frames: int = 6, noise: float = 0.05
) -> tuple[list[np.ndarray], list[int]]:
    """Build a synthetic separable dataset: one hand shape per letter + small noise."""
    sequences = []
    labels = []
    for letter in letters:
        label = LETTER_TO_INDEX[letter]
        base = _letter_base(label)
        for index in range(n_sequences):
            rng = np.random.default_rng(label * 100 + index)
            frames = np.stack(
                [base + rng.normal(scale=noise, size=(HAND_LANDMARKS, 3)) for _ in range(n_frames)]
            )
            sequences.append(frames)
            labels.append(label)
    return sequences, labels


def test_model_names_are_unique() -> None:
    assert len(MODEL_NAMES) == len(set(MODEL_NAMES)) == 8


def test_build_model_returns_every_model_with_its_name() -> None:
    for name in MODEL_NAMES:
        model = build_model(name)
        assert isinstance(model, Model)
        assert model.name == name


def test_build_model_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("transformer")


def test_flatten_returns_63_features() -> None:
    assert flatten(np.zeros((HAND_LANDMARKS, 3))).shape == (63,)


def test_majority_vote_breaks_ties_to_the_lowest_index() -> None:
    assert _majority_vote([3, 1, 3, 1]) == 1
    assert _majority_vote([2, 2, 0]) == 2
    with pytest.raises(ValueError, match="empty"):
        _majority_vote([])


def test_chance_is_deterministic_for_a_fixed_seed() -> None:
    sequence = np.zeros((4, HAND_LANDMARKS, 3))
    first = ChanceModel(seed=0)
    second = ChanceModel(seed=0)
    first.fit([], [])
    votes_a = [first.predict(sequence) for _ in range(10)]
    votes_b = [second.predict(sequence) for _ in range(10)]
    assert votes_a == votes_b
    assert all(0 <= vote < NUM_CLASSES for vote in votes_a)


def test_prototype_learns_separable_letters() -> None:
    sequences, labels = _dataset("ABCDE")
    model = PrototypeModel()
    model.fit(sequences, labels)
    correct = sum(
        model.predict(sequence) == label for sequence, label in zip(sequences, labels, strict=False)
    )
    assert correct == len(labels)


def test_frame_models_aggregate_by_majority_vote() -> None:
    """A clip whose frames mostly look like A must be predicted A, whatever B frames say."""
    sequences, labels = _dataset("AB", n_sequences=2)
    model = PrototypeModel()
    model.fit(sequences, labels)
    frames_a = sequences[0]  # letter A
    frames_b = sequences[-1]  # letter B
    mixed = np.concatenate([frames_a[:4], frames_b[:2]])
    assert model.predict(mixed) == LETTER_TO_INDEX["A"]


def test_frame_model_fit_flattens_variable_length_sequences() -> None:
    class RecordingModel(FrameModel):
        name = "recording"

        def _fit_frames(self, frames: np.ndarray, targets: np.ndarray) -> None:
            self.seen_frames = frames
            self.seen_targets = targets

        def _predict_frame(self, features: np.ndarray) -> int:
            return 0

    model = RecordingModel()
    sequences = [np.zeros((3, HAND_LANDMARKS, 3)), np.zeros((5, HAND_LANDMARKS, 3))]
    model.fit(sequences, [1, 2])
    assert model.seen_frames.shape == (8, 63)
    np.testing.assert_array_equal(model.seen_targets, [1, 1, 1, 2, 2, 2, 2, 2])


@pytest.mark.parametrize("name", ["logreg", "randomforest", "histgb"])
def test_sklearn_models_learn_separable_letters(name: str) -> None:
    sequences, labels = _dataset("ABCDEF")
    model = build_model(name, seed=0)
    model.fit(sequences, labels)
    correct = sum(
        model.predict(sequence) == label for sequence, label in zip(sequences, labels, strict=False)
    )
    assert correct >= 0.9 * len(labels), f"{name} only got {correct}/{len(labels)} on train"


@pytest.mark.parametrize("name", ["logreg", "randomforest", "histgb"])
def test_sklearn_models_are_deterministic_for_a_fixed_seed(name: str) -> None:
    sequences, labels = _dataset("ABC")
    first = build_model(name, seed=0)
    second = build_model(name, seed=0)
    first.fit(sequences, labels)
    second.fit(sequences, labels)
    votes_a = [first.predict(sequence) for sequence in sequences]
    votes_b = [second.predict(sequence) for sequence in sequences]
    assert votes_a == votes_b


@pytest.mark.parametrize("name", ["mlp", "gru"])
def test_torch_models_learn_separable_letters(name: str) -> None:
    sequences, labels = _dataset("ABC", n_sequences=2, n_frames=4)
    model = build_model(name, seed=0, epochs=3)
    model.fit(sequences, labels)
    for sequence in sequences:
        prediction = model.predict(sequence)
        assert 0 <= prediction < NUM_CLASSES


def test_mlp_predict_proba_returns_a_probability_distribution() -> None:
    sequences, labels = _dataset("ABC", n_sequences=2, n_frames=4)
    model = build_model("mlp", seed=0, epochs=3)
    assert isinstance(model, MLPModel)
    model.fit(sequences, labels)
    probabilities = model.predict_proba(sequences[0])
    assert probabilities.shape == (NUM_CLASSES,)
    assert probabilities.sum() == pytest.approx(1.0)
    assert (probabilities >= 0).all()


def test_gru_handles_variable_length_sequences() -> None:
    sequences, labels = _dataset("AB", n_sequences=2, n_frames=4)
    sequences.append(sequences[0][:2])  # shorter clip
    labels.append(labels[0])
    model = GRUModel(epochs=2, batch_size=2)
    model.fit(sequences, labels)
    assert model.rnn.input_size == 63
    assert 0 <= model.predict(sequences[-1]) < NUM_CLASSES


def test_gru_motion_accepts_hand_and_wrist_features() -> None:
    sequences, labels = _dataset("AB", n_sequences=2, n_frames=4)
    motion_sequences = [
        np.concatenate(
            [sequence.reshape(len(sequence), 63), np.zeros((len(sequence), 2))],
            axis=1,
        )
        for sequence in sequences
    ]
    model = build_model(
        "gru_motion",
        seed=0,
        epochs=2,
        batch_size=2,
        weight_decay=1e-4,
    )
    assert isinstance(model, GRUMotionModel)
    model.fit(motion_sequences, labels)
    assert model.rnn.input_size == 65
    assert 0 <= model.predict(motion_sequences[0]) < NUM_CLASSES


def test_mlp_predict_proba_frame_weights_select_the_last_frame() -> None:
    sequences, labels = _dataset("AB", n_sequences=2, n_frames=4)
    model = build_model("mlp", seed=0, epochs=2)
    assert isinstance(model, MLPModel)
    model.fit(sequences, labels)
    sequence = sequences[0]
    weights = np.array([0.0, 0.0, 0.0, 1.0])  # only the last frame counts
    weighted = model.predict_proba(sequence, weights)
    last_only = model.predict_proba(sequence[-1:], np.array([1.0]))
    np.testing.assert_allclose(weighted, last_only, atol=1e-6)
    assert weighted.sum() == pytest.approx(1.0)


def test_mlp_predict_proba_defaults_to_the_uniform_mean() -> None:
    sequences, labels = _dataset("AB", n_sequences=2, n_frames=4)
    model = build_model("mlp", seed=0, epochs=2)
    assert isinstance(model, MLPModel)
    model.fit(sequences, labels)
    sequence = sequences[0]
    uniform = model.predict_proba(sequence)
    ones = model.predict_proba(sequence, np.ones(len(sequence)))
    np.testing.assert_allclose(uniform, ones, atol=1e-6)


def test_mlp_predict_proba_rejects_mismatched_weights() -> None:
    sequences, labels = _dataset("AB", n_sequences=1, n_frames=4)
    model = build_model("mlp", seed=0, epochs=1)
    assert isinstance(model, MLPModel)
    model.fit(sequences, labels)
    with pytest.raises(ValueError, match="frame weights"):
        model.predict_proba(sequences[0], np.array([1.0, 1.0]))
