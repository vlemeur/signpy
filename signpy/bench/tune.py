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
    uv run --locked python -m signpy.bench.tune --model gru_motion --trials 30
    uv run --locked python -m signpy.bench.tune --model histgb --trials 30
    uv run --locked python -m signpy.bench.tune --model mlp --trials 50 --mirror-augment

With ``--mirror-augment``, every pool clip is doubled with its horizontally
mirrored twin (both chiralities per letter, see ``mirror_augment``). The
variant gets its own study (``signpy-<model>-augment``), MLflow experiment and
``tuning_<model>_augment.json`` file, so it never mixes with the raw baseline.

The best hyperparameters across all batches are printed and written to
``<root>/tuning_<model>.json`` (local cache, never committed). Studies persist
in ``<root>/optuna.db``: rerunning a command appends trials instead of starting
over. Finished runs already present in ``<root>/mlflow.db`` are imported once
so earlier batches also contribute to the best score. Every trial is tracked
in MLflow (SQLite backend, one run per trial: hyperparameters, per-fold scores
and the mean objective), tagged with the model name, comparable in the UI::

    just tune gru_motion 30  # run or resume a study
    just mlflow-ui           # http://localhost:5000

The test split stays sealed: once the best parameters are chosen, score them
once with ``python -m signpy.bench``.
"""

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import optuna
from joblib import Parallel, delayed
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)

from signpy.bench.dataset import Sample, load_dataset, mirror_augment, model_features
from signpy.bench.metrics import macro_accuracy
from signpy.bench.models import build_model
from signpy.bench.splits import SPLIT_TEST

TUNABLE_MODELS = ("mlp", "gru", "gru_motion", "histgb")


@dataclass
class Clip:
    """One clip's model-ready features, label and signer, computed once.

    Folds and trials reuse these features: normalizing landmarks (``plain()``
    or ``plain_motion()``) is expensive and must not be redone for every fold
    of every trial.
    """

    features: np.ndarray  # (n_frames, 21, 3) or (n_frames, 65) for gru_motion
    label: int
    signer: str


def tuning_pool(samples: list[Sample]) -> list[Sample]:
    """Return the tuning pool: train + validation signers, never the test split."""
    return [sample for sample in samples if sample.split != SPLIT_TEST]


def prepare_clips(samples: list[Sample], model: str | None = None) -> list[Clip]:
    """Compute every clip's model-specific features once, upfront."""
    return [
        Clip(features=model_features(sample, model), label=sample.label, signer=sample.signer)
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


def search_space(model: str) -> dict[str, BaseDistribution]:
    """Return the hyperparameter distributions for ``model``."""
    if model == "mlp":
        return {
            "hidden": IntDistribution(32, 256, log=True),
            "epochs": IntDistribution(20, 80),
            "lr": FloatDistribution(1e-4, 1e-2, log=True),
            "batch_size": CategoricalDistribution([16, 32, 64]),
        }
    if model == "gru":
        return {
            "hidden": IntDistribution(16, 128, log=True),
            "epochs": IntDistribution(15, 60),
            "lr": FloatDistribution(1e-4, 1e-2, log=True),
            "batch_size": CategoricalDistribution([4, 8, 16]),
        }
    if model == "gru_motion":
        return {
            "hidden": IntDistribution(16, 256, log=True),
            "epochs": IntDistribution(15, 80),
            "lr": FloatDistribution(1e-4, 1e-2, log=True),
            "batch_size": CategoricalDistribution([4, 8, 16]),
            "weight_decay": FloatDistribution(1e-6, 1e-1, log=True),
        }
    if model == "histgb":
        return {
            "learning_rate": FloatDistribution(0.01, 0.3, log=True),
            "max_iter": IntDistribution(50, 200),
            "max_leaf_nodes": IntDistribution(7, 63, log=True),
            "l2_regularization": FloatDistribution(1e-3, 10.0, log=True),
        }
    msg = f"No search space defined for model {model!r}. Expected one of {TUNABLE_MODELS}."
    raise ValueError(msg)


def suggest_params(trial: optuna.Trial, model: str) -> dict:
    """Suggest one hyperparameter set for ``model``."""
    params = {}
    for name, distribution in search_space(model).items():
        if isinstance(distribution, IntDistribution):
            params[name] = trial.suggest_int(
                name,
                distribution.low,
                distribution.high,
                step=distribution.step,
                log=distribution.log,
            )
        elif isinstance(distribution, FloatDistribution):
            params[name] = trial.suggest_float(
                name,
                distribution.low,
                distribution.high,
                step=distribution.step,
                log=distribution.log,
            )
        elif isinstance(distribution, CategoricalDistribution):
            params[name] = trial.suggest_categorical(name, distribution.choices)
        else:
            msg = f"Unsupported distribution for parameter {name!r}: {distribution!r}"
            raise TypeError(msg)
    return params


def open_study(model: str, root: Path, seed: int, suffix: str = "") -> optuna.Study:
    """Open or create the persistent Optuna study for ``model``.

    ``suffix`` separates variants (e.g. ``"-augment"`` for mirror-augmented
    pools) into their own study, so a variant never mixes its trials with the
    raw baseline study of the same model.
    """
    return optuna.create_study(
        study_name=f"signpy-{model}{suffix}",
        storage=f"sqlite:///{root / 'optuna.db'}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        load_if_exists=True,
    )


def _mlflow_params(raw_params: dict[str, str], distributions: dict[str, BaseDistribution]) -> dict:
    """Convert MLflow string parameters back to their Optuna types."""
    if set(raw_params) != set(distributions):
        msg = (
            f"MLflow parameters {sorted(raw_params)} do not match the search space "
            f"{sorted(distributions)}."
        )
        raise ValueError(msg)
    params = {}
    for name, distribution in distributions.items():
        raw = raw_params[name]
        if isinstance(distribution, IntDistribution):
            params[name] = int(raw)
        elif isinstance(distribution, FloatDistribution):
            params[name] = float(raw)
        elif isinstance(distribution, CategoricalDistribution):
            params[name] = next(
                (choice for choice in distribution.choices if str(choice) == raw),
                raw,
            )
        else:
            msg = f"Unsupported distribution for parameter {name!r}: {distribution!r}"
            raise TypeError(msg)
    return params


def import_mlflow_trials(
    study: optuna.Study,
    client: mlflow.tracking.MlflowClient,
    experiment_id: str,
    model: str,
) -> int:
    """Append finished historical MLflow runs that are absent from ``study``.

    Runs produced by a persistent study carry an ``optuna_study`` tag and are
    skipped. Other runs are imported once, identified by their MLflow run UUID,
    so existing history contributes to the best score without being duplicated.
    """
    distributions = search_space(model)
    imported_ids = {
        str(trial.system_attrs["mlflow_run_uuid"])
        for trial in study.trials
        if "mlflow_run_uuid" in trial.system_attrs
    }
    runs = []
    page_token: str | None = None
    while True:
        page = client.search_runs(
            [experiment_id],
            max_results=1000,
            page_token=page_token,
        )
        runs.extend(page)
        page_token = page.token
        if not page_token:
            break

    imported = 0
    for run in sorted(runs, key=lambda item: item.info.start_time):
        run_id = run.info.run_id
        if run_id in imported_ids or "optuna_study" in run.data.tags:
            continue
        value = run.data.metrics.get("macro_top1_loso")
        if run.info.status != "FINISHED" or value is None:
            continue
        try:
            trial = optuna.trial.create_trial(
                state=optuna.trial.TrialState.COMPLETE,
                value=float(value),
                params=_mlflow_params(run.data.params, distributions),
                distributions=distributions,
                system_attrs={"mlflow_run_uuid": run_id},
            )
        except ValueError as error:
            msg = f"Cannot import MLflow run {run.info.run_name!r}: {error}"
            raise ValueError(msg) from error
        study.add_trial(trial)
        imported_ids.add(run_id)
        imported += 1
    return imported


def score_fold(
    model: str,
    params: dict,
    seed: int,
    train: list[Clip],
    held_out: list[Clip],
    limit_threads: bool = False,
) -> float:
    """Fit one fold and return its macro top-1 on the held-out signer.

    With ``limit_threads=True`` (used in parallel workers), intra-fit threading
    is capped to 1 so concurrent workers do not oversubscribe the cores.
    """
    if limit_threads:
        import torch
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(1)
        context = threadpool_limits(limits=1)
    else:
        context = contextlib.nullcontext()
    with context:
        fitted = build_model(model, seed=seed, **params)
        fitted.fit([clip.features for clip in train], [clip.label for clip in train])
        y_true = [clip.label for clip in held_out]
        y_pred = [fitted.predict(clip.features) for clip in held_out]
    return macro_accuracy(y_true, y_pred)


def make_objective(
    model: str,
    folds: list[tuple[list[Clip], list[Clip]]],
    seed: int,
    track: bool = False,
    jobs: int = 1,
    run_tags: dict[str, str] | None = None,
) -> Callable[[optuna.Trial], float]:
    """Build the Optuna objective: mean macro top-1 across the signer folds.

    Folds are independent: with ``jobs > 1`` they are fitted in parallel
    worker processes (joblib), with identical results — same seeds, same fold
    order. MLflow logging stays in the parent process, so tracking is never
    written concurrently. With ``track=True``, each trial is logged as an
    MLflow run (hyperparameters, per-fold scores, mean objective).
    """

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model)
        context = (
            mlflow.start_run(
                run_name=f"{model}-trial-{trial.number}",
                tags=run_tags,
            )
            if track
            else contextlib.nullcontext()
        )
        with context:
            if track:
                mlflow.log_params(params)
            if jobs == 1:
                scores = [
                    score_fold(model, params, seed, train, held_out) for train, held_out in folds
                ]
            else:
                scores = Parallel(n_jobs=jobs)(
                    delayed(score_fold)(model, params, seed, train, held_out, limit_threads=True)
                    for train, held_out in folds
                )
            for fold_index, score in enumerate(scores):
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
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="parallel folds per trial (0 = all cores, 1 = sequential)",
    )
    parser.add_argument(
        "--mirror-augment",
        action="store_true",
        help="train on each clip plus its mirrored twin (both chiralities); "
        "uses a separate study, MLflow experiment and tuning file",
    )
    args = parser.parse_args(argv)
    jobs = args.jobs or os.cpu_count() or 1
    suffix = "-augment" if args.mirror_augment else ""  # study, experiment, logs
    file_suffix = "_augment" if args.mirror_augment else ""  # tuning file

    samples = load_dataset(args.root / "annotations.csv", args.root / "landmarks")
    pool = tuning_pool(samples)
    if args.mirror_augment:
        pool = mirror_augment(pool)
    folds = signer_folds(prepare_clips(pool, args.model))
    print(
        f"tuning {args.model}{suffix}: {len(pool)} clips from {len(folds)} signers, "
        f"{len(folds)} folds per trial on {jobs} job(s), {args.trials} new trials "
        f"({len(folds) * args.trials} fits total)"
    )

    mlflow.set_tracking_uri(f"sqlite:///{args.root / 'mlflow.db'}")
    experiment = mlflow.set_experiment(f"signpy-{args.model}{suffix}")
    study = open_study(args.model, args.root, args.seed, suffix=suffix)
    imported = import_mlflow_trials(
        study,
        mlflow.tracking.MlflowClient(),
        experiment.experiment_id,
        args.model,
    )
    if study.trials:
        print(
            f"resuming {study.study_name}: {len(study.trials)} existing trials "
            f"({imported} imported from MLflow)"
        )
    study.optimize(
        make_objective(
            args.model,
            folds,
            args.seed,
            track=True,
            jobs=jobs,
            run_tags={
                "optuna_study": study.study_name,
                "model": args.model,
                "mirror_augment": str(args.mirror_augment),
            },
        ),
        n_trials=args.trials,
    )

    print(f"\nbest macro top-1 (leave-one-signer-out): {study.best_value:.3f}")
    print("best params:", json.dumps(study.best_params))
    output = args.root / f"tuning_{args.model}{file_suffix}.json"
    payload = json.dumps(
        {
            "model": args.model,
            "mirror_augment": args.mirror_augment,
            "trials": len(study.trials),
            "batch_trials": args.trials,
            "seed": args.seed,
            "folds": len(folds),
            "best_value": study.best_value,
            "best_params": study.best_params,
        },
        indent=2,
    )
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(output)
    print(f"saved to {output} ({len(study.trials)} total trials)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
