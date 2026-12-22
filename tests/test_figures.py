"""Tests for the seaborn tuning figures (offline, synthetic Optuna/MLflow dbs)."""

from pathlib import Path

import optuna
from mlflow.tracking import MlflowClient
from optuna.trial import TrialState, create_trial

from signpy.bench.figures import (
    build_figure,
    build_model_figure,
    load_mlflow_scores,
    load_trials,
    main,
    variant_label,
)
from signpy.bench.tune import search_space

PARAMS = {"hidden": 64, "epochs": 30, "lr": 1e-3, "batch_size": 32}


def _write_studies(root: Path) -> None:
    """Write two tiny studies with completed trials into a fresh Optuna db."""
    storage = f"sqlite:///{(root / 'optuna.db').resolve()}"
    distributions = search_space("mlp")
    for name, scores in (("signpy-mlp", [0.5, 0.7]), ("signpy-mlp-augment", [0.8])):
        study = optuna.create_study(study_name=name, storage=storage, direction="maximize")
        for score in scores:
            study.add_trial(
                create_trial(
                    state=TrialState.COMPLETE,
                    value=score,
                    params=PARAMS,
                    distributions=distributions,
                )
            )


def _write_mlflow(root: Path) -> None:
    """Write finished scoring runs into a fresh MLflow db (no global state)."""
    client = MlflowClient(tracking_uri=f"sqlite:///{(root / 'mlflow.db').resolve()}")
    for name, scores in (("signpy-mlp", [0.5, 0.7]), ("signpy-gru", [0.6])):
        experiment_id = client.create_experiment(name)
        for score in scores:
            run = client.create_run(experiment_id)
            client.log_metric(run.info.run_id, "macro_top1_loso", score)
            client.set_terminated(run.info.run_id, status="FINISHED")


def test_variant_label_marks_the_augment_variant() -> None:
    assert variant_label("signpy-mlp") == "mlp"
    assert variant_label("signpy-mlp-augment") == "mlp + mirror augment"


def test_load_trials_reads_completed_trials_and_skips_missing_studies(tmp_path: Path) -> None:
    _write_studies(tmp_path)
    trials = load_trials(tmp_path, ("signpy-mlp", "signpy-mlp-augment", "signpy-absent"))
    assert set(trials) == {"mlp", "mlp + mirror augment"}
    assert sorted(row["score"] for row in trials["mlp"]) == [0.5, 0.7]
    assert trials["mlp + mirror augment"][0]["hidden"] == 64


def test_load_mlflow_scores_reads_finished_runs_of_every_experiment(tmp_path: Path) -> None:
    _write_mlflow(tmp_path)
    scores = load_mlflow_scores(tmp_path)
    assert set(scores) == {"mlp", "gru"}
    assert sorted(scores["mlp"]) == [0.5, 0.7]
    assert scores["gru"] == [0.6]


def test_build_figure_covers_every_param_and_score(tmp_path: Path) -> None:
    _write_studies(tmp_path)
    figure = build_figure(load_trials(tmp_path, ("signpy-mlp", "signpy-mlp-augment")))
    titles = {ax.get_title() for ax in figure.axes}
    assert {"hidden", "epochs", "lr", "batch_size"} <= titles
    assert any("score" in title for title in titles)


def test_build_model_figure_sorts_models_by_best_score() -> None:
    figure = build_model_figure({"gru": [0.6, 0.4], "mlp": [0.7, 0.5], "histgb": [0.65]})
    labels = [tick.get_text() for tick in figure.axes[0].get_yticklabels()]
    assert [label.split("  ")[0] for label in labels] == ["mlp", "histgb", "gru"]
    assert "n=2" in labels[0] and "n=1" in labels[1]


def test_main_writes_the_pngs(tmp_path: Path) -> None:
    _write_studies(tmp_path)
    _write_mlflow(tmp_path)
    output = tmp_path / "assets" / "tuning.png"
    models_output = tmp_path / "assets" / "models.png"
    argv = [
        "--root",
        str(tmp_path),
        "--output",
        str(output),
        "--models-output",
        str(models_output),
    ]
    assert main(argv) == 0
    for path in (output, models_output):
        assert path.is_file()
        assert path.stat().st_size > 5000
