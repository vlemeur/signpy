"""Tests for the benchmark runner and the test-scored-once guard."""

import numpy as np
import pytest

from signpy.bench import synth
from signpy.bench.run import (
    TEST_MARKER,
    dataset_fingerprint,
    main,
    render_report,
    score_split,
)


@pytest.fixture()
def corpus(tmp_path):
    root = tmp_path / "data"
    synth.make_synthetic_corpus(
        root, n_signers=20, videos_per_signer=1, min_frames=6, max_frames=10
    )
    return root


def test_score_split_validation_labels_every_result(corpus) -> None:
    pytest.importorskip("torch")  # mlp/gru need the optional torch extra
    results = score_split(corpus, "validation", bench="synthetic-smoke", seed=0)
    assert [result.model for result in results] == ["chance", "prototype", "mlp", "gru"]
    for result in results:
        assert result.bench == "synthetic-smoke"
        assert result.split == "validation"
        assert 0.0 <= result.top1 <= 1.0
        assert 0.0 <= result.macro <= 1.0
        assert 0.0 <= result.bad_letter_acceptance <= 1.0
        assert result.matrix.shape == (26, 26)
        assert len(result.per_letter) == 26


def test_test_split_is_scored_only_once_per_model(corpus) -> None:
    score_split(corpus, "test", model_names=["chance"], bench="synthetic-smoke", seed=0)
    assert (corpus / TEST_MARKER).exists()
    with pytest.raises(RuntimeError, match="already scored"):
        score_split(corpus, "test", model_names=["chance"], bench="synthetic-smoke-again", seed=0)
    results = score_split(
        corpus,
        "test",
        model_names=["chance"],
        bench="synthetic-smoke-forced",
        seed=0,
        force_test=True,
    )
    assert results[0].bench == "synthetic-smoke-forced"


def test_score_split_rejects_tiny_roster(corpus) -> None:
    tiny = corpus.parent / "tiny"
    synth.make_synthetic_corpus(tiny, n_signers=4, videos_per_signer=1)
    with pytest.raises(ValueError, match="train signers"):
        score_split(tiny, "validation")


def test_render_report_cites_bench_and_split(corpus) -> None:
    pytest.importorskip("torch")  # mlp/gru need the optional torch extra
    results = score_split(corpus, "validation", bench="synthetic-smoke", seed=0)
    report = render_report(results, synthetic=True)
    assert "| synthetic-smoke | validation | chance |" in report
    assert "SYNTHETIC" in report
    assert "Top-1 per letter" in report


def test_dataset_fingerprint_is_stable(corpus) -> None:
    assert dataset_fingerprint(corpus / "manifest.csv") == dataset_fingerprint(
        corpus / "manifest.csv"
    )


def test_main_writes_report(corpus, tmp_path, capsys) -> None:
    report_path = tmp_path / "reports" / "validation.md"
    exit_code = main(
        [
            "--root",
            str(corpus),
            "--split",
            "validation",
            "--models",
            "chance",
            "prototype",
            "--bench",
            "synthetic-smoke",
            "--report",
            str(report_path),
        ]
    )
    assert exit_code == 0
    content = report_path.read_text(encoding="utf-8")
    assert "synthetic-smoke" in content
    assert "prototype" in content
    assert np.isfinite(1.0)
