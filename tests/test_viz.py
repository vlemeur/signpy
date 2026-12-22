"""Tests for the tuning-distribution visualization (offline, synthetic MLflow db)."""

from pathlib import Path

import mlflow
import plotly.graph_objects as go

from signpy.bench.viz import build_figure, load_scores, main, summarize


def _write_runs(root: Path) -> None:
    """Write a tiny MLflow backend: two models, plus runs that must be skipped."""
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').resolve()}")
    for model, values in (("mlp", [0.5, 0.7]), ("gru", [0.8])):
        mlflow.set_experiment(f"signpy-{model}")
        for value in values:
            with mlflow.start_run():
                mlflow.log_metric("macro_top1_loso", value)
    # A run without the metric, a failed run and a non-signpy experiment are ignored.
    mlflow.set_experiment("signpy-mlp")
    with mlflow.start_run():
        mlflow.log_metric("other_metric", 0.1)
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("signpy-mlp")
    assert experiment is not None
    failed = client.create_run(experiment.experiment_id)
    client.log_metric(failed.info.run_id, "macro_top1_loso", 0.99)
    client.set_terminated(failed.info.run_id, status="FAILED")
    mlflow.set_experiment("Default")
    with mlflow.start_run():
        mlflow.log_metric("macro_top1_loso", 0.99)


def test_load_scores_groups_finished_runs_by_model(tmp_path: Path) -> None:
    _write_runs(tmp_path)
    scores = load_scores(tmp_path)
    assert set(scores) == {"mlp", "gru"}
    assert sorted(scores["mlp"]) == [0.5, 0.7]
    assert scores["gru"] == [0.8]


def test_summarize_and_figure_cover_every_model(tmp_path: Path) -> None:
    _write_runs(tmp_path)
    scores = load_scores(tmp_path)
    lines = summarize(scores)
    assert len(lines) == 2
    # Sorted by descending mean: gru (0.8) before mlp (0.6).
    assert lines[0].startswith("gru")
    assert lines[1].startswith("mlp")

    figure = build_figure(scores)
    assert isinstance(figure, go.Figure)
    assert [trace.name for trace in figure.data] == ["gru (n=1)", "mlp (n=2)"]


def test_main_writes_the_html_report(tmp_path: Path) -> None:
    _write_runs(tmp_path)
    output = tmp_path / "report.html"
    assert main(["--root", str(tmp_path), "--output", str(output)]) == 0
    assert "macro_top1_loso" in output.read_text(encoding="utf-8")


def test_main_without_tuning_runs_returns_1(tmp_path: Path) -> None:
    assert main(["--root", str(tmp_path)]) == 1
