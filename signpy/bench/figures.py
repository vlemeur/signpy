"""Render seaborn figures of the tuning studies for the documentation.

Reads the persistent Optuna studies from ``<root>/optuna.db`` and draws the
distribution of every hyperparameter across completed trials, colored by study
variant (raw vs mirror-augment), plus the distribution of trial scores with
each variant's best marked. A second figure compares the trial-score
distributions of every tuned model, read from ``<root>/mlflow.db`` (MLflow
also holds models never imported into an Optuna study, e.g. ``gru``). The PNGs
are committed under ``assets/`` and embedded in ``PROTOCOL.md``.

Usage (user-run)::

    uv run --locked python -m signpy.bench.figures \
        --root data --output assets/tuning_parameters.png \
        --models-output assets/model_scores.png
    just figures
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
import seaborn as sns

STUDY_PREFIX = "signpy-"
DEFAULT_STUDIES = ("signpy-mlp", "signpy-mlp-augment")
CATEGORICAL_MAX_VALUES = 8
PALETTE = ("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860")


def variant_label(study_name: str) -> str:
    """Return the display label of a study: ``mlp-augment`` -> ``mlp + mirror augment``."""
    name = study_name.removeprefix(STUDY_PREFIX)
    if name.endswith("-augment"):
        return f"{name.removesuffix('-augment')} + mirror augment"
    return name


def load_trials(root: Path, study_names: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    """Return completed trials of each study, labeled by variant.

    Each trial is a dict of its hyperparameters plus ``"score"`` (the LOSO
    macro top-1 objective). Studies missing from the database are skipped.
    """
    storage = f"sqlite:///{(root / 'optuna.db').resolve()}"
    trials: dict[str, list[dict[str, Any]]] = {}
    for name in study_names:
        try:
            study = optuna.load_study(study_name=name, storage=storage)
        except KeyError:
            continue
        rows = []
        for trial in study.trials:
            if trial.state != optuna.trial.TrialState.COMPLETE or trial.value is None:
                continue
            rows.append({**trial.params, "score": float(trial.value)})
        if rows:
            trials[variant_label(name)] = rows
    return trials


def load_mlflow_scores(root: Path) -> dict[str, list[float]]:
    """Return finished tuning scores per variant from the MLflow db.

    Every ``signpy-*`` experiment contributes its FINISHED runs carrying a
    ``macro_top1_loso`` metric. Unlike the Optuna studies, MLflow also holds
    models that were never imported into a study (e.g. ``gru``).
    """
    uri = f"sqlite:///{(root / 'mlflow.db').resolve()}"
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    scores: dict[str, list[float]] = {}
    for experiment in client.search_experiments():
        if not experiment.name.startswith(STUDY_PREFIX):
            continue
        values = []
        page_token: str | None = None
        while True:
            page = client.search_runs(
                [experiment.experiment_id], max_results=1000, page_token=page_token
            )
            for run in page:
                value = run.data.metrics.get("macro_top1_loso")
                if run.info.status == "FINISHED" and value is not None:
                    values.append(float(value))
            page_token = page.token
            if not page_token:
                break
        if values:
            scores[variant_label(experiment.name)] = values
    return scores


def _param_kind(values: list[Any]) -> str:
    """Classify a hyperparameter as ``categorical`` or ``numeric``."""
    unique = {str(v) for v in values}
    if len(unique) <= CATEGORICAL_MAX_VALUES and any(isinstance(v, str) for v in values):
        return "categorical"
    if len(unique) <= CATEGORICAL_MAX_VALUES and all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values
    ):
        return "categorical"
    return "numeric"


def build_figure(trials: dict[str, list[dict[str, Any]]]) -> plt.Figure:
    """Build the parameter + score distribution figure, one panel per parameter."""
    sns.set_theme(style="whitegrid", font_scale=1.1)
    labels = list(trials)
    param_names = sorted({k for rows in trials.values() for k in rows[0] if k != "score"})
    panels = param_names + ["score"]
    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    figure, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, panel in zip(axes_flat, panels, strict=False):
        if panel == "score":
            for label, color in zip(labels, PALETTE, strict=False):
                values = [row["score"] for row in trials[label]]
                sns.kdeplot(x=values, ax=ax, color=color, fill=True, alpha=0.25, label=label)
                best = max(values)
                ax.axvline(best, color=color, linestyle="--", linewidth=1.2)
                ax.annotate(
                    f"best {best:.3f}",
                    xy=(best, ax.get_ylim()[1] * 0.9),
                    color=color,
                    fontsize=9,
                    rotation=90,
                    va="top",
                    ha="right",
                )
            ax.set_title("Trial score (LOSO macro top-1)")
            ax.set_xlabel("score")
        else:
            kinds = {
                label: _param_kind([row[panel] for row in trials[label] if panel in row])
                for label in labels
            }
            kind = "categorical" if any(k == "categorical" for k in kinds.values()) else "numeric"
            if kind == "categorical":
                data = pd.DataFrame(
                    [
                        {"variant": label, "value": str(row[panel])}
                        for label in labels
                        for row in trials[label]
                        if panel in row
                    ]
                )
                sns.countplot(
                    data=data,
                    x="value",
                    hue="variant",
                    ax=ax,
                    palette=PALETTE[: len(labels)],
                    order=sorted(data["value"].unique()),
                )
                ax.set_xlabel("")
            else:
                all_values = [
                    float(row[panel]) for rows in trials.values() for row in rows if panel in row
                ]
                log_scale = min(all_values) > 0 and max(all_values) / min(all_values) > 20
                for label, color in zip(labels, PALETTE, strict=False):
                    values = np.array([float(row[panel]) for row in trials[label] if panel in row])
                    if log_scale:
                        values = np.log10(values)
                    sns.histplot(
                        x=values,
                        ax=ax,
                        color=color,
                        label=label,
                        kde=True,
                        stat="density",
                        alpha=0.35,
                        bins=12,
                        line_kws={"linewidth": 1.5},
                    )
                if log_scale:
                    ticks = np.arange(
                        np.floor(np.log10(min(all_values))),
                        np.ceil(np.log10(max(all_values))) + 1,
                    )
                    ax.set_xticks(ticks)
                    ax.set_xticklabels([f"$10^{{{int(t)}}}$" for t in ticks])
            ax.set_title(panel)
        ax.legend(fontsize=8)

    for ax in axes_flat[len(panels) :]:
        ax.axis("off")
    figure.suptitle("Optuna tuning trials — hyperparameter and score distributions", y=1.0)
    figure.tight_layout()
    return figure


def build_model_figure(scores: dict[str, list[float]]) -> plt.Figure:
    """Build the per-model score distribution figure (box + strip + best markers).

    Models are sorted by best trial score, descending. Each row shows a boxplot
    of the tuning-trial LOSO macro top-1 scores with every trial drawn as a
    point (failed trials stay visible), and a diamond marks the best trial.
    """
    sns.set_theme(style="whitegrid", font_scale=1.1)
    labels = sorted(scores, key=lambda label: max(scores[label]), reverse=True)
    colors = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(labels)}
    data = pd.DataFrame(
        [{"model": label, "score": value} for label in labels for value in scores[label]]
    )
    figure, ax = plt.subplots(figsize=(9, 0.9 * len(labels) + 1.8))
    sns.boxplot(
        data=data,
        x="score",
        y="model",
        order=labels,
        hue="model",
        hue_order=labels,
        palette=colors,
        dodge=False,
        legend=False,
        width=0.5,
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=data,
        x="score",
        y="model",
        order=labels,
        hue="model",
        hue_order=labels,
        palette=colors,
        dodge=False,
        legend=False,
        size=3.5,
        alpha=0.35,
        jitter=0.25,
        ax=ax,
    )
    for index, label in enumerate(labels):
        best = max(scores[label])
        ax.plot(best, index, marker="D", markersize=7, color="black", zorder=5)
        ax.annotate(
            f"best {best:.3f}",
            (best, index),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([f"{label}  (n={len(scores[label])})" for label in labels])
    ax.set_title("Tuning trial scores by model — LOSO macro top-1")
    ax.set_xlabel("score")
    ax.set_ylabel("")
    ax.margins(x=0.08)
    figure.tight_layout()
    return figure


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: load the studies and write the figure PNGs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--studies", nargs="+", default=list(DEFAULT_STUDIES))
    parser.add_argument("--output", type=Path, default=Path("assets/tuning_parameters.png"))
    parser.add_argument(
        "--models-output",
        type=Path,
        default=None,
        help="also write the per-model score figure (reads <root>/mlflow.db)",
    )
    args = parser.parse_args(argv)

    trials = load_trials(args.root, tuple(args.studies))
    if not trials:
        print(f"no completed trial found in {args.root / 'optuna.db'}")
        return 1
    for label, rows in trials.items():
        scores = [row["score"] for row in rows]
        print(f"{label}: n={len(rows)} best={max(scores):.4f} mean={np.mean(scores):.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build_figure(trials).savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"saved to {args.output}")

    if args.models_output is not None:
        model_scores = load_mlflow_scores(args.root)
        if not model_scores:
            print(f"no finished run found in {args.root / 'mlflow.db'}")
            return 1
        for label, values in sorted(
            model_scores.items(), key=lambda item: max(item[1]), reverse=True
        ):
            print(f"{label}: n={len(values)} best={max(values):.4f} mean={np.mean(values):.4f}")
        args.models_output.parent.mkdir(parents=True, exist_ok=True)
        build_model_figure(model_scores).savefig(args.models_output, dpi=150, bbox_inches="tight")
        print(f"saved to {args.models_output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
