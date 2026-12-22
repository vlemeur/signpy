"""Tests for the Optuna tuning module (offline, synthetic dataset)."""

import json

import numpy as np
import optuna
import pytest

from signpy.bench.dataset import Sample, load_dataset, mirror_augment
from signpy.bench.splits import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VALIDATION
from signpy.bench.synth import write_synthetic_dataset
from signpy.bench.tune import (
    Clip,
    import_mlflow_trials,
    main,
    make_objective,
    open_study,
    prepare_clips,
    signer_folds,
    suggest_params,
    tuning_pool,
)
from signpy.landmarks.scoring import HAND_LANDMARKS, MIDDLE_MCP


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
        ("gru_motion", {"hidden", "epochs", "lr", "batch_size", "weight_decay"}),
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


def test_gru_motion_objective_uses_motion_features(tmp_path, monkeypatch) -> None:
    """End-to-end: the tuning pool feeds 65-feature clips to gru_motion."""
    monkeypatch.setattr("signpy.bench.tune.suggest_params", _fast_params)
    write_synthetic_dataset(tmp_path, letters="ABCDE", n_frames=3)
    samples = load_dataset(tmp_path / "annotations.csv", tmp_path / "landmarks")
    signers = sorted({sample.signer for sample in samples})[:2]
    pool = [sample for sample in samples if sample.signer in signers]
    folds = signer_folds(prepare_clips(pool, "gru_motion"))
    assert folds[0][0][0].features.shape == (3, 65)

    objective = make_objective("gru_motion", folds, seed=0)
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=1)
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


def test_import_mlflow_trials_is_persistent_and_idempotent(tmp_path) -> None:
    """Historical runs join the study once and managed runs are not reimported."""
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = mlflow.set_experiment("signpy-mlp")
    params = {"hidden": 64, "epochs": 20, "lr": 1e-3, "batch_size": 32}
    with mlflow.start_run(run_name="mlp-trial-0"):
        mlflow.log_params(params)
        mlflow.log_metric("macro_top1_loso", 0.75)

    study = open_study("mlp", tmp_path, seed=0)
    client = mlflow.tracking.MlflowClient()
    assert import_mlflow_trials(study, client, experiment.experiment_id, "mlp") == 1
    assert study.best_value == 0.75
    assert study.best_params == params
    assert import_mlflow_trials(study, client, experiment.experiment_id, "mlp") == 0

    with mlflow.start_run(
        run_name="mlp-trial-1",
        tags={"optuna_study": study.study_name},
    ):
        mlflow.log_params(params)
        mlflow.log_metric("macro_top1_loso", 0.99)
    assert import_mlflow_trials(study, client, experiment.experiment_id, "mlp") == 0
    assert study.best_value == 0.75

    resumed = open_study("mlp", tmp_path, seed=0)
    assert len(resumed.trials) == 1
    assert resumed.best_value == 0.75


def test_main_resumes_study_and_keeps_the_global_best(tmp_path, monkeypatch) -> None:
    """A weaker second batch appends trials without replacing the best result."""
    monkeypatch.setattr("signpy.bench.tune.load_dataset", lambda *args: [])
    monkeypatch.setattr("signpy.bench.tune.prepare_clips", lambda samples, model=None: [])
    monkeypatch.setattr("signpy.bench.tune.signer_folds", lambda clips: [([], [])])
    values = iter([0.8, 0.5])
    monkeypatch.setattr(
        "signpy.bench.tune.make_objective",
        lambda *args, **kwargs: lambda trial: next(values),
    )
    arguments = [
        "--root",
        str(tmp_path),
        "--model",
        "mlp",
        "--trials",
        "1",
        "--jobs",
        "1",
    ]

    assert main(arguments) == 0
    first = json.loads((tmp_path / "tuning_mlp.json").read_text(encoding="utf-8"))
    assert first["best_value"] == 0.8
    assert first["trials"] == 1

    assert main(arguments) == 0
    second = json.loads((tmp_path / "tuning_mlp.json").read_text(encoding="utf-8"))
    assert second["best_value"] == 0.8
    assert second["trials"] == 2
    assert second["batch_trials"] == 1
    study = optuna.load_study(
        study_name="signpy-mlp",
        storage=f"sqlite:///{tmp_path / 'optuna.db'}",
    )
    assert len(study.trials) == 2


def test_main_tags_mlflow_runs_with_the_model_name(tmp_path, monkeypatch) -> None:
    """Every tracked run carries its model name as an MLflow tag."""
    import mlflow

    monkeypatch.setattr("signpy.bench.tune.load_dataset", lambda *args: [])
    monkeypatch.setattr("signpy.bench.tune.prepare_clips", lambda samples, model=None: [])
    monkeypatch.setattr("signpy.bench.tune.signer_folds", lambda clips: [([], [])])
    monkeypatch.setattr("signpy.bench.tune.score_fold", lambda *args, **kwargs: 0.5)

    arguments = ["--root", str(tmp_path), "--model", "gru", "--trials", "1", "--jobs", "1"]
    assert main(arguments) == 0

    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("signpy-gru")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.tags["model"] == "gru"
    assert runs[0].data.tags["optuna_study"] == "signpy-gru"


def test_open_study_suffix_separates_variants(tmp_path) -> None:
    raw = open_study("mlp", tmp_path, seed=0)
    augment = open_study("mlp", tmp_path, seed=0, suffix="-augment")
    assert raw.study_name == "signpy-mlp"
    assert augment.study_name == "signpy-mlp-augment"


def test_mirrored_twins_stay_in_their_signer_fold() -> None:
    """Augmented clips keep their signer: no leakage across LOSO folds."""

    def _sample(signer: str) -> Sample:
        frames = np.zeros((2, HAND_LANDMARKS, 3))
        frames[:, MIDDLE_MCP, 1] = -1.0  # non-zero hand scale
        return Sample(video_id=signer, signer=signer, letter="A", frames=frames, split=SPLIT_TRAIN)

    clips = prepare_clips(mirror_augment([_sample("alice"), _sample("bob")]))
    assert len(clips) == 4
    folds = signer_folds(clips)
    assert len(folds) == 2
    for train, held_out in folds:
        assert {clip.signer for clip in train}.isdisjoint({clip.signer for clip in held_out})
        assert len(held_out) == 2  # the held-out signer's original + twin


def test_main_mirror_augment_uses_a_separate_study_and_tuning_file(tmp_path, monkeypatch) -> None:
    """The augment variant never mixes with the raw baseline study or file."""
    monkeypatch.setattr("signpy.bench.tune.load_dataset", lambda *args: [])
    monkeypatch.setattr("signpy.bench.tune.prepare_clips", lambda samples, model=None: [])
    monkeypatch.setattr("signpy.bench.tune.signer_folds", lambda clips: [([], [])])
    monkeypatch.setattr(
        "signpy.bench.tune.make_objective",
        lambda *args, **kwargs: lambda trial: 0.7,
    )
    arguments = [
        "--root",
        str(tmp_path),
        "--model",
        "mlp",
        "--trials",
        "1",
        "--jobs",
        "1",
        "--mirror-augment",
    ]
    assert main(arguments) == 0

    payload = json.loads((tmp_path / "tuning_mlp_augment.json").read_text(encoding="utf-8"))
    assert payload["mirror_augment"] is True
    assert payload["best_value"] == 0.7
    assert not (tmp_path / "tuning_mlp.json").exists()
    summaries = optuna.get_all_study_summaries(storage=f"sqlite:///{tmp_path / 'optuna.db'}")
    assert {summary.study_name for summary in summaries} == {"signpy-mlp-augment"}
