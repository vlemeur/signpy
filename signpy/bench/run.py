"""Run the fingerspelling benchmark on the local dataset and write reports.

Every model is fitted on the train split only. Validation is used for all
tuning; the test split is scored at most once per final model, enforced by a
local marker file (``<root>/test_scored.json``, never committed). The marker
key is a fingerprint of the dataset: re-annotating or re-extracting data
changes it and legitimizes a new scoring under a new protocol run, but
re-scoring the same dataset to tune on the test is blocked.

CLI (user-run, after landmark extraction)::

    uv run --locked python -m signpy.bench --root data --split validation \
        --models chance prototype logreg randomforest histgb mlp gru gru_motion \
        --bench validation --report reports/validation.md
    uv run --locked python -m signpy.bench --root data --split test \
        --models chance prototype logreg randomforest histgb mlp gru gru_motion \
        --bench test --report reports/test.md
"""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from signpy.bench.dataset import (
    LETTERS,
    NUM_CLASSES,
    Sample,
    load_dataset,
    model_features,
    split_samples,
)
from signpy.bench.metrics import accuracy, confusion_matrix, macro_accuracy, per_letter_accuracy
from signpy.bench.models import MODEL_NAMES, Model, build_model
from signpy.bench.splits import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLITS,
    assign_splits,
    validate_split_counts,
)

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
    per_letter: dict[str, float]
    matrix: np.ndarray


def evaluate_model(model: Model, samples: list[Sample], bench: str, split: str) -> BenchResult:
    """Score a fitted model on samples; every number is labeled bench + split."""
    y_true = [sample.label for sample in samples]
    y_pred = [model.predict(model_features(sample, model.name)) for sample in samples]
    return BenchResult(
        bench=bench,
        split=split,
        model=model.name,
        n_samples=len(samples),
        top1=accuracy(y_true, y_pred),
        macro=macro_accuracy(y_true, y_pred),
        per_letter=per_letter_accuracy(y_true, y_pred),
        matrix=confusion_matrix(y_true, y_pred),
    )


def dataset_fingerprint(annotations_path: Path, landmarks_dir: Path) -> str:
    """Return a stable fingerprint of the dataset (anti re-scoring drift).

    Covers the annotation file content and every landmark cache file's name,
    size and mtime: re-annotating or re-extracting changes the fingerprint,
    which legitimizes a new test scoring under a new protocol run.
    """
    digest = hashlib.sha256()
    digest.update(annotations_path.read_bytes())
    for path in sorted(landmarks_dir.glob("*.npz")):
        stat = path.stat()
        digest.update(path.name.encode())
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
    return digest.hexdigest()[:16]


def _load_marker(root: Path) -> dict[str, dict[str, str]]:
    path = root / TEST_MARKER
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_marker(root: Path, marker: dict[str, dict[str, str]]) -> None:
    (root / TEST_MARKER).write_text(json.dumps(marker, indent=2, sort_keys=True), encoding="utf-8")


def assert_test_not_scored(
    root: Path, fingerprint: str, model_names: list[str], force: bool
) -> None:
    """Enforce the protocol: the test split is scored at most once per model.

    Checked before any fitting, so a blocked run never trains anything.
    """
    if force:
        return
    already = _load_marker(root).get(fingerprint, {})
    for name in model_names:
        if name in already:
            msg = (
                f"Model {name!r} was already scored on the test split for this dataset "
                f"(bench {already[name]!r}). The protocol allows a single test scoring per "
                "final model; all tuning happens on validation. Rerun with --force only on "
                "explicit approval of a new protocol run."
            )
            raise RuntimeError(msg)


def record_test_scoring(root: Path, fingerprint: str, model_names: list[str], bench: str) -> None:
    """Record a test scoring in the marker file (pair of assert_test_not_scored)."""
    marker = _load_marker(root)
    entry = marker.setdefault(fingerprint, {})
    for name in model_names:
        entry[name] = bench
    _save_marker(root, marker)


def score_split(
    root: Path,
    split: str,
    model_names: list[str] | None = None,
    bench: str = "bench",
    seed: int = 0,
    force_test: bool = False,
) -> list[BenchResult]:
    """Fit every model on train and score it on ``split``.

    For ``split == "test"`` the once-only guard is checked before any fitting
    and recorded in the marker after the scoring.
    """
    if model_names is None:
        model_names = list(MODEL_NAMES)
    root = Path(root)
    annotations_path = root / "annotations.csv"
    landmarks_dir = root / "landmarks"
    samples = load_dataset(annotations_path, landmarks_dir)
    assignment = assign_splits({sample.signer for sample in samples})
    validate_split_counts(assignment)
    train = split_samples(samples, SPLIT_TRAIN)
    target = split_samples(samples, split)
    if not train or not target:
        msg = f"Split {split!r} is empty; check the dataset."
        raise ValueError(msg)
    fingerprint = dataset_fingerprint(annotations_path, landmarks_dir)
    if split == SPLIT_TEST:
        assert_test_not_scored(root, fingerprint, model_names, force_test)
    train_labels = [sample.label for sample in train]
    train_features: dict[bool, list[np.ndarray]] = {}
    results = []
    for name in model_names:
        use_motion = name == "gru_motion"
        if use_motion not in train_features:
            train_features[use_motion] = [model_features(sample, name) for sample in train]
        model = build_model(name, seed=seed)
        model.fit(train_features[use_motion], train_labels)
        results.append(evaluate_model(model, target, bench, split))
    if split == SPLIT_TEST:
        record_test_scoring(root, fingerprint, model_names, bench)
    return results


def render_report(results: list[BenchResult]) -> str:
    """Render a markdown report; every row cites its bench and its split."""
    lines = [
        "| bench | split | model | samples | top-1 | macro |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            f"| {result.bench} | {result.split} | {result.model} | {result.n_samples} "
            f"| {result.top1:.3f} | {result.macro:.3f} |"
        )
    for result in results:
        label = f"{result.model} ({result.bench} / {result.split})"
        lines.append("")
        lines.append(f"### Top-1 per letter — {label}")
        lines.append("")
        present = [letter for letter in LETTERS if letter in result.per_letter]
        lines.append("| " + " | ".join(present) + " |")
        lines.append("|" + "---|" * len(present))
        lines.append(
            "| " + " | ".join(f"{result.per_letter[letter]:.2f}" for letter in present) + " |"
        )
        lines.append("")
        lines.append(f"### Confusion matrix — {label}")
        lines.append("")
        lines.append("Rows: true letter. Columns: predicted letter. Empty letters are omitted.")
        lines.append("")
        indexes = [
            index
            for index in range(NUM_CLASSES)
            if result.matrix[index].sum() > 0 or result.matrix[:, index].sum() > 0
        ]
        header = ["\\"] + [LETTERS[index] for index in indexes]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for row in indexes:
            cells = [LETTERS[row]] + [str(result.matrix[row, column]) for column in indexes]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: score one split and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"), help="dataset cache root")
    parser.add_argument("--split", default="validation", choices=list(SPLITS))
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
    report = render_report(results)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
