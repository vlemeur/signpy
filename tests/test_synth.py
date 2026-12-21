"""Tests for the synthetic corpus generator and the full-pipeline smoke test."""

import numpy as np

from signpy.bench.dataset import load_dataset
from signpy.bench.run import score_split
from signpy.bench.splits import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VALIDATION, validate_split_counts
from signpy.bench.synth import synthetic_signers, write_synthetic_dataset


def test_synthetic_signers_cover_the_frozen_minimums() -> None:
    signers = synthetic_signers()
    assert {split: len(names) for split, names in signers.items()} == {
        SPLIT_TRAIN: 12,
        SPLIT_VALIDATION: 3,
        SPLIT_TEST: 3,
    }
    assignment = {name: split for split, names in signers.items() for name in names}
    validate_split_counts(assignment)


def test_write_synthetic_dataset_is_deterministic(tmp_path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    write_synthetic_dataset(first)
    write_synthetic_dataset(second)
    first_samples = load_dataset(first / "annotations.csv", first / "landmarks")
    second_samples = load_dataset(second / "annotations.csv", second / "landmarks")
    assert len(first_samples) == len(second_samples) == 18 * 26
    for sample_a, sample_b in zip(first_samples, second_samples, strict=True):
        assert sample_a.video_id == sample_b.video_id
        assert sample_a.letter == sample_b.letter
        assert sample_a.split == sample_b.split
        np.testing.assert_array_equal(sample_a.frames, sample_b.frames)


def test_synthetic_corpus_smoke_tests_the_full_pipeline(tmp_path) -> None:
    """End-to-end smoke test: dataset -> splits -> fit -> score -> report numbers.

    On this separable synthetic corpus the prototype must be perfect and the
    logistic regression near-perfect on every split; otherwise the plumbing
    (not the data) is broken. These numbers are NOT evaluation results.
    """
    write_synthetic_dataset(tmp_path)
    for split in (SPLIT_VALIDATION, SPLIT_TEST):
        results = score_split(
            tmp_path,
            split,
            model_names=["chance", "prototype", "logreg"],
            bench="synthetic-smoke",
        )
        by_model = {result.model: result for result in results}
        assert by_model["prototype"].top1 == 1.0, split
        assert by_model["prototype"].macro == 1.0, split
        assert by_model["logreg"].top1 >= 0.9, split
        assert 0.0 <= by_model["chance"].top1 <= 0.2, split
        for result in results:
            assert result.n_samples == 3 * 26
            assert result.bench == "synthetic-smoke"
            assert result.split == split
            assert len(result.per_letter) == 26
