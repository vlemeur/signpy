"""Tests for the benchmark runner (offline, synthetic dataset)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from signpy.bench.dataset import LETTER_TO_INDEX, landmarks_name
from signpy.bench.run import main, render_report, score_split
from signpy.bench.splits import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VALIDATION, split_for_signer
from signpy.landmarks.scoring import HAND_LANDMARKS


def _fake_signers() -> dict[str, list[str]]:
    """Return fake signer names covering the frozen split minimums."""
    by_split = {SPLIT_TRAIN: [], SPLIT_VALIDATION: [], SPLIT_TEST: []}
    targets = {SPLIT_TRAIN: 12, SPLIT_VALIDATION: 3, SPLIT_TEST: 3}
    for index in range(500):
        name = f"signer{index:03d}"
        split = split_for_signer(name)
        if len(by_split[split]) < targets[split]:
            by_split[split].append(name)
        if all(len(by_split[split]) >= targets[split] for split in targets):
            break
    return by_split


def _letter_frames(label: int, seed: int, n_frames: int = 4) -> np.ndarray:
    """Return one letter's frames: a distinct hand shape per letter + small noise."""
    base = np.random.default_rng(1000 + label).normal(size=(HAND_LANDMARKS, 3))
    base[0] = (0.0, 0.0, 0.0)
    base[9] = (0.0, -1.0, 0.0)
    rng = np.random.default_rng(seed)
    return np.stack(
        [base + rng.normal(scale=0.05, size=(HAND_LANDMARKS, 3)) for _ in range(n_frames)]
    )


def _write_dataset(root: Path, signers: dict[str, list[str]], letters: str = "AB") -> None:
    """Write a synthetic separable dataset: annotations.csv + landmark caches."""
    landmarks = root / "landmarks"
    landmarks.mkdir(parents=True, exist_ok=True)
    rows = []
    for split_signers in signers.values():
        for signer_index, signer in enumerate(split_signers):
            for letter in letters:
                label = LETTER_TO_INDEX[letter]
                frames = _letter_frames(label, seed=label * 100 + signer_index)
                np.savez(landmarks / landmarks_name(signer, letter), frames=frames)
                rows.append((signer, "Title", letter, "1.0", "2.0"))
    with (root / "annotations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video_id", "title", "letter", "start_s", "end_s"])
        writer.writerows(rows)


def test_score_split_validation_end_to_end(tmp_path) -> None:
    _write_dataset(tmp_path, _fake_signers())
    results = score_split(tmp_path, "validation", model_names=["chance", "prototype"], bench="t1")
    assert [result.model for result in results] == ["chance", "prototype"]
    for result in results:
        assert result.bench == "t1"
        assert result.split == "validation"
        assert result.n_samples == 3 * 2  # 3 validation signers x 2 letters
        assert 0.0 <= result.top1 <= 1.0
        assert result.matrix.shape == (26, 26)
    # The synthetic dataset is separable: the prototype must generalize.
    assert results[1].top1 == 1.0


def test_score_split_enforces_minimum_signer_counts(tmp_path) -> None:
    signers = _fake_signers()
    _write_dataset(
        tmp_path, {SPLIT_TRAIN: signers[SPLIT_TRAIN], SPLIT_VALIDATION: [], SPLIT_TEST: []}
    )
    with pytest.raises(ValueError, match="validation"):
        score_split(tmp_path, "validation", model_names=["chance"])


def test_test_split_is_scored_at_most_once_per_model(tmp_path) -> None:
    _write_dataset(tmp_path, _fake_signers())
    results = score_split(tmp_path, "test", model_names=["prototype"], bench="t1")
    assert results[0].split == "test"
    marker = json.loads((tmp_path / "test_scored.json").read_text(encoding="utf-8"))
    assert "prototype" in next(iter(marker.values()))

    with pytest.raises(RuntimeError, match="already scored"):
        score_split(tmp_path, "test", model_names=["prototype"], bench="t2")

    # An explicit protocol override allows a new scoring.
    again = score_split(tmp_path, "test", model_names=["prototype"], bench="t2", force_test=True)
    assert again[0].bench == "t2"


def test_test_guard_names_the_blocked_model(tmp_path) -> None:
    _write_dataset(tmp_path, _fake_signers())
    score_split(tmp_path, "test", model_names=["prototype"], bench="t1")
    with pytest.raises(RuntimeError, match="prototype"):
        score_split(tmp_path, "test", model_names=["chance", "prototype"], bench="t2")


def test_new_dataset_content_allows_a_new_test_scoring(tmp_path) -> None:
    signers = _fake_signers()
    _write_dataset(tmp_path, signers)
    score_split(tmp_path, "test", model_names=["prototype"], bench="t1")
    # Re-extracting a clip changes the fingerprint: this is a new dataset,
    # so a new protocol run is legitimate.
    clip = tmp_path / "landmarks" / landmarks_name(signers[SPLIT_TRAIN][0], "A")
    frames = np.load(clip)["frames"]
    np.savez(clip, frames=frames + 0.01)
    results = score_split(tmp_path, "test", model_names=["prototype"], bench="t2")
    assert results[0].bench == "t2"


def test_score_split_uses_motion_features_for_gru_motion(tmp_path, monkeypatch) -> None:
    _write_dataset(tmp_path, _fake_signers())
    seen = {}

    class FakeModel:
        name = "gru_motion"

        def fit(self, sequences, labels) -> None:
            seen["fit"] = sequences[0].shape

        def predict(self, sequence) -> int:
            seen["predict"] = sequence.shape
            return 0

    monkeypatch.setattr("signpy.bench.run.build_model", lambda name, seed=0: FakeModel())
    results = score_split(tmp_path, "validation", model_names=["gru_motion"])
    assert seen == {"fit": (4, 65), "predict": (4, 65)}
    assert results[0].model == "gru_motion"


def test_render_report_cites_bench_and_split(tmp_path) -> None:
    _write_dataset(tmp_path, _fake_signers())
    results = score_split(tmp_path, "validation", model_names=["prototype"], bench="t1")
    report = render_report(results)
    assert "| t1 | validation | prototype |" in report
    assert "Top-1 per letter" in report
    assert "Confusion matrix" in report


def test_main_writes_the_report(tmp_path) -> None:
    _write_dataset(tmp_path, _fake_signers())
    report_path = tmp_path / "report.md"
    exit_code = main(
        [
            "--root",
            str(tmp_path),
            "--split",
            "validation",
            "--models",
            "prototype",
            "--bench",
            "t1",
            "--report",
            str(report_path),
        ]
    )
    assert exit_code == 0
    assert "| t1 | validation | prototype |" in report_path.read_text(encoding="utf-8")
