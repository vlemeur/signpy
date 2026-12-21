"""Tests for the Optuna tuning module (offline, synthetic dataset)."""

import numpy as np
import optuna
import pytest

from signpy.bench.dataset import Sample, load_dataset
from signpy.bench.splits import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VALIDATION
from signpy.bench.synth import write_synthetic_dataset
from signpy.bench.tune import (
    Clip,
    make_objective,
    prepare_clips,
    signer_folds,
    suggest_params,
    tuning_pool,
)
from signpy.landmarks.scoring import HAND_LANDMARKS


def _sample(signer: str, split: str, letter: str = "A") -> Sample:
    return Sample(
        video_id=signer,
        signer=signer,
        letter=letter,
        frames=np.zeros((2, HAND_LANDMARKS, 3)),
        split=split,
    )


def _clip(signer: str) -> Clip:
    return Clip(features=np.zeros((2, HAND_LANDMARKS, 3)), label=0, signer=signer)


def test_tuning_pool_excludes_the_test_split() -> None:
    samples = [
        _sample("a", SPLIT_TRAIN),
        _sample("b", SPLIT_VALIDATION),
        _sample("c", SPLIT_TEST),
    ]
    pool = tuning_pool(samples)
    assert [sample.signer for sample in pool] == ["a", "b"]


def test_signer_folds_hold_out_each_signer_exactly_once() -> None:
    clips = [_clip("alice"), _clip("bob"), _clip("carol")]
    folds = signer_folds(clips)
    assert len(folds) == 3
    held_out_signers = []
    for train, held_out in folds:
        train_signers = {clip.signer for clip in train}
        held_out_signers_in_fold = {clip.signer for clip in held_out}
        # No signer on both sides: no frame leakage across the fold.
        assert train_signers.isdisjoint(held_out_signers_in_fold)
        assert len(held_out_signers_in_fold) == 1
        held_out_signers.extend(held_out_signers_in_fold)
        assert len(train) + len(held_out) == len(clips)
    assert sorted(held_out_signers) == ["alice", "bob", "carol"]


def test_suggest_params_covers_every_tunable_model() -> None:
    for model, expected_keys in (
        ("mlp", {"hidden", "epochs", "lr", "batch_size"}),
        ("gru", {"hidden", "epochs", "lr", "batch_size"}),
        ("histgb", {"learning_rate", "max_iter", "max_leaf_nodes", "l2_regularization"}),
    ):
        # A fresh trial per model: parameter names overlap across models with
        # different ranges, which a single shared trial would reject.
        trial = optuna.create_study().ask()
        assert set(suggest_params(trial, model)) == expected_keys
    with pytest.raises(ValueError, match="No search space"):
        suggest_params(optuna.create_study().ask(), "prototype")


def _fast_params(trial, model: str) -> dict:
    """Tiny hyperparameters so integration tests stay fast."""
    if model == "histgb":
        return {"learning_rate": 0.1, "max_iter": 5, "max_leaf_nodes": 3, "l2_regularization": 0.1}
    return {"hidden": 8, "epochs": 2, "lr": 1e-3, "batch_size": 8}


def test_objective_returns_a_bounded_score(tmp_path, monkeypatch) -> None:
    """End-to-end: real folds + real model fits on a reduced synthetic pool."""
    monkeypatch.setattr("signpy.bench.tune.suggest_params", _fast_params)
    write_synthetic_dataset(tmp_path, letters="ABCDE", n_frames=3)
    samples = load_dataset(tmp_path / "annotations.csv", tmp_path / "landmarks")
    # Keep 3 signers so the study stays fast: 3 folds per trial.
    signers = sorted({sample.signer for sample in samples})[:3]
    pool = [sample for sample in samples if sample.signer in signers]
    folds = signer_folds(prepare_clips(pool))
    assert len(folds) == 3

    objective = make_objective("histgb", folds, seed=0)
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=2)

    assert 0.0 <= study.best_value <= 1.0


def test_parallel_folds_match_sequential(tmp_path, monkeypatch) -> None:
    """Parallel folds (jobs=2) must give exactly the sequential scores.

    Same fixed params, same model seed: parallelism changes nothing but speed.
    """
    monkeypatch.setattr("signpy.bench.tune.suggest_params", _fast_params)
    write_synthetic_dataset(tmp_path, letters="ABCDE", n_frames=3)
    samples = load_dataset(tmp_path / "annotations.csv", tmp_path / "landmarks")
    signers = sorted({sample.signer for sample in samples})[:3]
    pool = [sample for sample in samples if sample.signer in signers]
    folds = signer_folds(prepare_clips(pool))

    def run(jobs: int) -> float:
        objective = make_objective("histgb", folds, seed=0, jobs=jobs)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=1)
        return study.best_value

    assert run(jobs=2) == pytest.approx(run(jobs=1))


def test_tracked_objective_logs_mlflow_runs(tmp_path, monkeypatch) -> None:
    """With track=True, each trial leaves an MLflow run with params and metrics."""
    import mlflow

    monkeypatch.setattr("signpy.bench.tune.suggest_params", _fast_params)
    write_synthetic_dataset(tmp_path, letters="ABCDE", n_frames=3)
    samples = load_dataset(tmp_path / "annotations.csv", tmp_path / "landmarks")
    signers = sorted({sample.signer for sample in samples})[:2]
    pool = [sample for sample in samples if sample.signer in signers]
    folds = signer_folds(prepare_clips(pool))

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("test-tuning")
    objective = make_objective("histgb", folds, seed=0, track=True)
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=1)

    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("test-tuning")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    metrics = runs[0].data.metrics
    assert "macro_top1_loso" in metrics
    assert "fold_macro_top1" in metrics
    assert "max_iter" in runs[0].data.params
