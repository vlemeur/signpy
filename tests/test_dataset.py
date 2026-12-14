"""Tests for the dataset manifest and the synthetic corpus."""

import numpy as np
import pytest

from signpy.bench import dataset, synth
from signpy.bench.dataset import LETTERS, load_dataset, load_manifest, split_samples
from signpy.bench.splits import SPLITS, split_for_signer


def test_synthetic_corpus_roundtrip(tmp_path) -> None:
    manifest_path = synth.make_synthetic_corpus(tmp_path, n_signers=20, videos_per_signer=2)
    rows = load_manifest(manifest_path)
    assert len(rows) == 40
    samples = load_dataset(manifest_path, tmp_path)
    assert len(samples) == 40
    for sample in samples:
        assert sample.letter in LETTERS
        assert sample.split == split_for_signer(sample.signer)
        assert sample.frames.shape[1:] == (21, 3)
        normalized = sample.normalized()
        assert normalized.shape == sample.frames.shape


def test_synthetic_corpus_covers_all_splits(tmp_path) -> None:
    manifest_path = synth.make_synthetic_corpus(tmp_path, n_signers=20, videos_per_signer=2)
    samples = load_dataset(manifest_path, tmp_path)
    covered = {sample.split for sample in samples}
    assert covered == set(SPLITS)


def test_synthetic_corpus_has_dynamic_letters(tmp_path) -> None:
    manifest_path = synth.make_synthetic_corpus(tmp_path, n_signers=26, videos_per_signer=1)
    letters = {sample.letter for sample in load_dataset(manifest_path, tmp_path)}
    assert {"J", "Z"} <= letters


def test_load_manifest_rejects_bad_letter(tmp_path) -> None:
    manifest_path = synth.make_synthetic_corpus(tmp_path, n_signers=2, videos_per_signer=1)
    rows = load_manifest(manifest_path)
    rows[0]["letter"] = "1"
    dataset.write_manifest(rows, manifest_path)
    with pytest.raises(ValueError, match="Invalid letter"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_bad_columns(tmp_path) -> None:
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text("video_id,signer\nv1,s1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected manifest columns"):
        load_manifest(manifest_path)


def test_load_sample_rejects_wrong_landmark_shape(tmp_path) -> None:
    manifest_path = synth.make_synthetic_corpus(tmp_path, n_signers=2, videos_per_signer=1)
    rows = load_manifest(manifest_path)
    np.savez(tmp_path / rows[0]["landmarks_path"], frames=np.zeros((4, 5, 3)))
    with pytest.raises(ValueError, match="shape"):
        load_dataset(manifest_path, tmp_path)


def test_split_samples_filters_by_split(tmp_path) -> None:
    manifest_path = synth.make_synthetic_corpus(tmp_path, n_signers=20, videos_per_signer=1)
    samples = load_dataset(manifest_path, tmp_path)
    for split in SPLITS:
        subset = split_samples(samples, split)
        assert all(sample.split == split for sample in subset)
    with pytest.raises(ValueError, match="Unknown split"):
        split_samples(samples, "limbo")


def test_letters_are_the_26_uppercase_letters() -> None:
    assert dataset.NUM_CLASSES == 26
    assert "".join(LETTERS) == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
