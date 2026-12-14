"""Run the M0-M3 fingerspelling benchmark on a manifest and write reports.

Every model is fitted on the train split only. Validation is used for all
tuning; the test split is scored at most once per final model, enforced by
a local marker file (``<root>/test_scored.json``, never committed).

CLI (user-run, after collection)::

    uv run --locked python -m signpy.bench --root data --split validation \
        --models M0 M1 M2 M3 --bench j3-validation --report reports/validation.md
    uv run --locked python -m signpy.bench --root data --split test \
        --models M0 M1 M2 M3 --bench j5-test --report reports/test.md
"""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from signpy.bench.dataset import LETTERS, load_dataset, split_samples
from signpy.bench.metrics import (
    accuracy,
    bad_letter_acceptance_rate,
    confusion_matrix,
    macro_accuracy,
    per_letter_accuracy,
)
from signpy.bench.models import MODEL_NAMES, Model, build_model
from signpy.bench.splits import SPLIT_TEST, SPLIT_TRAIN, assign_splits, validate_split_counts

TEST_MARKER = "test_scored.json"


@dataclass
class BenchResult:
    """Scores of one model on one split of one bench run."""

    bench: str
    split: str
    model: str
    n_samples: int
    top1: float
    macro: float
    bad_letter_acceptance: float
    per_letter: dict[str, float]
    matrix: np.ndarray


def evaluate_model(
    model: Model, samples: list, bench: str, split: str, seed: int = 0
) -> BenchResult:
    """Score a fitted model on samples; every number is labeled bench + split."""
    y_true = [sample.label for sample in samples]
    y_pred = [model.predict(sample.normalized()) for sample in samples]
    sequences = [sample.normalized() for sample in samples]
    return BenchResult(
        bench=bench,
        split=split,
        model=model.name,
        n_samples=len(samples),
        top1=accuracy(y_true, y_pred),
        macro=macro_accuracy(y_true, y_pred),
        bad_letter_acceptance=bad_letter_acceptance_rate(
            model.predict, sequences, y_true, seed=seed
        ),
        per_letter=per_letter_accuracy(y_true, y_pred),
        matrix=confusion_matrix(y_true, y_pred),
    )


def dataset_fingerprint(manifest_path: Path) -> str:
    """Return a stable fingerprint of the manifest (anti re-scoring drift)."""
    return hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()[:16]


def _load_test_marker(root: Path) -> dict[str, dict[str, str]]:
    path = root / TEST_MARKER
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_test_marker(root: Path, marker: dict[str, dict[str, str]]) -> None:
    (root / TEST_MARKER).write_text(json.dumps(marker, indent=2, sort_keys=True), encoding="utf-8")


def assert_test_not_scored(root: Path, fingerprint: str, model_name: str, force: bool) -> None:
    """Enforce the protocol: the test split is scored at most once per model."""
    marker = _load_test_marker(root)
    if not force and model_name in marker.get(fingerprint, {}):
        msg = (
            f"Model {model_name} was already scored on the test split for this dataset. "
            "The protocol allows a single test scoring per final model; rerun with --force only "
            "on explicit approval of a new protocol run."
        )
        raise RuntimeError(msg)


def score_split(
    root: Path,
    split: str,
    model_names: list[str] | None = None,
    bench: str = "bench",
    seed: int = 0,
    force_test: bool = False,
) -> list[BenchResult]:
    """Fit every model on train and score it on ``split``.

    For ``split == "test"`` the once-only guard is checked before and
    recorded after the scoring.
    """
    if model_names is None:
        model_names = list(MODEL_NAMES)
    root = Path(root)
    manifest_path = root / "manifest.csv"
    samples = load_dataset(manifest_path, root)
    assignment = assign_splits({sample.signer for sample in samples})
    validate_split_counts(assignment)
    train = split_samples(samples, SPLIT_TRAIN)
    target = split_samples(samples, split)
    if not train or not target:
        msg = f"Split {split!r} is empty; check the manifest."
        raise ValueError(msg)
    fingerprint = dataset_fingerprint(manifest_path)
    for name in model_names:
        if split == SPLIT_TEST:
            assert_test_not_scored(root, fingerprint, name, force_test)
    train_sequences = [sample.normalized() for sample in train]
    train_labels = [sample.label for sample in train]
    results = []
    for name in model_names:
        model = build_model(name, seed=seed)
        model.fit(train_sequences, train_labels)
        results.append(evaluate_model(model, target, bench, split, seed=seed))
    if split == SPLIT_TEST:
        marker = _load_test_marker(root)
        entry = marker.setdefault(fingerprint, {})
        for name in model_names:
            entry[name] = bench
        _save_test_marker(root, marker)
    return results


def render_report(results: list[BenchResult], synthetic: bool = False) -> str:
    """Render a markdown report; every row cites its bench and its split."""
    lines = [
        "| bench | split | modèle | échantillons | top-1 | macro | acceptation mauvaises lettres |"
    ]
    lines.append("|---|---|---|---|---|---|---|")
    for result in results:
        lines.append(
            f"| {result.bench} | {result.split} | {result.model} | {result.n_samples} "
            f"| {result.top1:.3f} | {result.macro:.3f} | {result.bad_letter_acceptance:.3f} |"
        )
    lines.append("")
    if synthetic:
        lines.append(
            "> SYNTHÉTIQUE : chiffres produits sur le corpus généré par `signpy.bench.synth`, "
            "hors ligne. Ils valident le pipeline, ce ne sont PAS des résultats d'évaluation."
        )
        lines.append("")
    for result in results:
        lines.append(f"### Top-1 par lettre — {result.model} ({result.bench} / {result.split})")
        lines.append("")
        lines.append("| " + " | ".join(LETTERS) + " |")
        lines.append("|" + "---|" * len(LETTERS))
        lines.append(
            "| " + " | ".join(f"{result.per_letter[letter]:.2f}" for letter in LETTERS) + " |"
        )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: score one split and append the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"), help="dataset cache root")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    parser.add_argument("--bench", default="bench", help="bench run label cited in the report")
    parser.add_argument("--report", type=Path, default=None, help="markdown report to write")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="override the test scored-once guard")
    args = parser.parse_args(argv)
    results = score_split(
        root=args.root,
        split=args.split,
        model_names=args.models,
        bench=args.bench,
        seed=args.seed,
        force_test=args.force,
    )
    report = render_report(results, synthetic=args.bench.startswith("synthetic"))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
