"""Plot the distribution of tuning scores per model from the MLflow backend.

Trials carry no ``model`` parameter, but every model is tuned in its own MLflow
experiment (``signpy-<model>``), so the model name is recovered from the
experiment name — existing runs need no re-run. Every finished run of every
``signpy-*`` experiment is pooled and its leave-one-signer-out macro top-1 is
plotted as one box per model with all trial points drawn, plus a printed
summary (count, mean, std, min, median, max).

Usage (user-run)::

    uv run --locked python -m signpy.bench.viz
    just viz   # writes data/tuning_distributions.html (local cache, never committed)
"""

import argparse
import sys
from pathlib import Path

import mlflow
import numpy as np
import plotly.graph_objects as go

EXPERIMENT_PREFIX = "signpy-"
DEFAULT_METRIC = "macro_top1_loso"


def load_scores(root: Path, metric: str = DEFAULT_METRIC) -> dict[str, list[float]]:
    """Return the ``metric`` of every finished tuning run, grouped by model.

    The model is read from the MLflow experiment name (``signpy-<model>``);
    runs without the metric (failed, running or unrelated) are skipped.
    """
    database = (root / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{database}")
    client = mlflow.tracking.MlflowClient()
    scores: dict[str, list[float]] = {}
    for experiment in client.search_experiments():
        if not experiment.name.startswith(EXPERIMENT_PREFIX):
            continue
        model = experiment.name.removeprefix(EXPERIMENT_PREFIX)
        page_token: str | None = None
        while True:
            page = client.search_runs(
                [experiment.experiment_id],
                max_results=1000,
                page_token=page_token,
            )
            for run in page:
                value = run.data.metrics.get(metric)
                if run.info.status == "FINISHED" and value is not None:
                    scores.setdefault(model, []).append(float(value))
            page_token = page.token
            if not page_token:
                break
    return scores


def _by_mean(scores: dict[str, list[float]]) -> list[tuple[str, list[float]]]:
    """Return ``(model, values)`` pairs sorted by descending mean score."""
    return sorted(scores.items(), key=lambda item: -float(np.mean(item[1])))


def summarize(scores: dict[str, list[float]]) -> list[str]:
    """Return one printable line per model: count, mean, std, min, median, max."""
    lines = []
    for model, values in _by_mean(scores):
        array = np.asarray(values)
        lines.append(
            f"{model:<12} n={len(values):<4} mean={array.mean():.3f} "
            f"std={array.std():.3f} min={array.min():.3f} "
            f"median={np.median(array):.3f} max={array.max():.3f}"
        )
    return lines


def build_figure(scores: dict[str, list[float]], metric: str = DEFAULT_METRIC) -> go.Figure:
    """Build one box plot per model, with every trial drawn as a point."""
    figure = go.Figure()
    for model, values in _by_mean(scores):
        figure.add_trace(
            go.Box(
                y=values,
                name=f"{model} (n={len(values)})",
                boxpoints="all",
                jitter=0.4,
                pointpos=0,
                marker={"size": 4, "opacity": 0.5},
                line={"width": 1},
            )
        )
    figure.update_layout(
        title=f"Distribution of {metric} across tuning trials, per model",
        xaxis_title="model",
        yaxis_title=metric,
        showlegend=False,
        template="plotly_white",
    )
    return figure


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: print the per-model summary and write the HTML plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--metric", default=DEFAULT_METRIC)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output or args.root / "tuning_distributions.html"

    scores = load_scores(args.root, args.metric)
    if not scores:
        print(f"no finished run with metric {args.metric!r} in {args.root / 'mlflow.db'}")
        return 1
    for line in summarize(scores):
        print(line)
    # Plotly.js is inlined so the report opens without network access.
    build_figure(scores, args.metric).write_html(output, include_plotlyjs=True)
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
