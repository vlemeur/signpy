"""Hyperparameter tuning with Optuna over signer-level cross-validation.

The tuning pool is train + validation signers only: the test split is never
loaded here, let alone scored. Each trial is evaluated with
leave-one-signer-out cross-validation over the pool — the model is fitted on
every signer but one and scored on the held-out signer, and the trial's
objective is the mean macro top-1 across folds. Every trial is therefore
judged across all pool signers instead of a single lucky split, which matters
with only a handful of validation signers.

Usage (user-run)::

    uv run --locked python -m signpy.bench.tune --model mlp --trials 30
    uv run --locked python -m signpy.bench.tune --model gru --trials 15
    uv run --locked python -m signpy.bench.tune --model histgb --trials 30

The best hyperparameters are printed and written to ``<root>/tuning_<model>.json``
(local cache, never committed). Every trial is also tracked in MLflow under
``<root>/mlflow.db`` (SQLite backend, one run per trial: hyperparameters,
per-fold scores and the mean objective), comparable in the UI::

    just tune mlp 30       # run a study
    just mlflow-ui         # http://localhost:5000

The test split stays sealed: once the best parameters are chosen, score them
once with ``python -m signpy.bench``.
"""

import argparse
import contextlib
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import optuna

from signpy.bench.dataset import Sample, load_dataset
from signpy.bench.metrics import macro_accuracy
from signpy.bench.models import build_model
from signpy.bench.splits import SPLIT_TEST

TUNABLE_MODELS = ("mlp", "gru", "histgb")


@dataclass
class Clip:
    """One clip's normalized features, label and signer, computed once.

    Folds and trials reuse these features: normalizing landmarks (``plain()``)
    is expensive and must not be redone for every fold of every trial.
    """

    features: np.ndarray  # (n_frames, 21, 3) normalized landmarks
    label: int
    signer: str


def tuning_pool(samples: list[Sample]) -> list[Sample]:
    """Return the tuning pool: train + validation signers, never the test split."""
    return [sample for sample in samples if sample.split != SPLIT_TEST]


def prepare_clips(samples: list[Sample]) -> list[Clip]:
    """Normalize every clip of the pool once, upfront."""
    return [
        Clip(features=sample.plain(), label=sample.label, signer=sample.signer)
        for sample in samples
    ]


def signer_folds(clips: list[Clip]) -> list[tuple[list[Clip], list[Clip]]]:
    """Return leave-one-signer-out ``(train, held_out)`` folds.

    Every signer of the pool is held out exactly once, and a signer never
    appears on both sides of a fold, so no frame leaks across the split.
    """
    signers = sorted({clip.signer for clip in clips})
    return [
        (
            [clip for clip in clips if clip.signer != held_out],
            [clip for clip in clips if clip.signer == held_out],
        )
        for held_out in signers
    ]


def suggest_params(trial: optuna.Trial, model: str) -> dict:
    """Suggest one hyperparameter set for ``model``."""
    if model == "mlp":
        return {
            "hidden": trial.suggest_int("hidden", 32, 256, log=True),
            "epochs": trial.suggest_int("epochs", 20, 80),
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        }
    if model == "gru":
        return {
            "hidden": trial.suggest_int("hidden", 16, 128, log=True),
            "epochs": trial.suggest_int("epochs", 15, 60),
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [4, 8, 16]),
        }
    if model == "histgb":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 50, 200),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 63, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        }
    msg = f"No search space defined for model {model!r}. Expected one of {TUNABLE_MODELS}."
    raise ValueError(msg)


def make_objective(
    model: str, folds: list[tuple[list[Clip], list[Clip]]], seed: int, track: bool = False
) -> Callable[[optuna.Trial], float]:
    """Build the Optuna objective: mean macro top-1 across the signer folds.

    With ``track=True``, each trial is logged as an MLflow run (hyperparameters,
    per-fold scores, mean objective) in the currently configured experiment.
    """

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model)
        context = (
            mlflow.start_run(run_name=f"{model}-trial-{trial.number}")
            if track
            else contextlib.nullcontext()
        )
        with context:
            if track:
                mlflow.log_params(params)
            scores = []
            for fold_index, (train, held_out) in enumerate(folds):
                fitted = build_model(model, seed=seed, **params)
                fitted.fit([clip.features for clip in train], [clip.label for clip in train])
                y_true = [clip.label for clip in held_out]
                y_pred = [fitted.predict(clip.features) for clip in held_out]
                score = macro_accuracy(y_true, y_pred)
                scores.append(score)
                if track:
                    mlflow.log_metric("fold_macro_top1", score, step=fold_index)
            mean_score = float(np.mean(scores))
            if track:
                mlflow.log_metric("macro_top1_loso", mean_score)
            return mean_score

    return objective


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: run one tuning study and save the best parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(TUNABLE_MODELS))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    samples = load_dataset(args.root / "annotations.csv", args.root / "landmarks")
    pool = tuning_pool(samples)
    folds = signer_folds(prepare_clips(pool))
    print(
        f"tuning {args.model}: {len(pool)} clips from {len(folds)} signers, "
        f"{len(folds)} folds per trial, {args.trials} trials "
        f"({len(folds) * args.trials} fits total)"
    )

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    mlflow.set_tracking_uri(f"sqlite:///{args.root / 'mlflow.db'}")
    mlflow.set_experiment(f"signpy-{args.model}")
    study.optimize(make_objective(args.model, folds, args.seed, track=True), n_trials=args.trials)

    print(f"\nbest macro top-1 (leave-one-signer-out): {study.best_value:.3f}")
    print("best params:", json.dumps(study.best_params))
    output = args.root / f"tuning_{args.model}.json"
    output.write_text(
        json.dumps(
            {
                "model": args.model,
                "trials": args.trials,
                "seed": args.seed,
                "folds": len(folds),
                "best_value": study.best_value,
                "best_params": study.best_params,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
