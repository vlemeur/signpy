"""Tests for the final-model export (offline, synthetic dataset)."""

import json
from pathlib import Path

import numpy as np
import pytest

from signpy.bench.artifact import load_artifact, save_artifact
from signpy.bench.export import main
from signpy.bench.models import ChanceModel, GRUMotionModel, MLPModel, build_model
from signpy.bench.synth import write_synthetic_dataset

TINY_PARAMS = {
    "mlp": {"hidden": 8, "epochs": 2, "lr": 1e-3, "batch_size": 8},
    "gru": {"hidden": 8, "epochs": 2, "lr": 1e-3, "batch_size": 8},
    "gru_motion": {"hidden": 8, "epochs": 2, "lr": 1e-3, "batch_size": 8, "weight_decay": 0.0},
    "histgb": {"learning_rate": 0.1, "max_iter": 5, "max_leaf_nodes": 3, "l2_regularization": 0.1},
}
EXPECTED_CONTRACT = {
    "mlp": {"framework": "pytorch", "features": "plain", "aggregation": "majority_vote"},
    "gru": {"framework": "pytorch", "features": "plain", "aggregation": "last_hidden"},
    "gru_motion": {
        "framework": "pytorch",
        "features": "plain_motion",
        "aggregation": "last_hidden",
    },
    "histgb": {"framework": "sklearn", "features": "plain", "aggregation": "majority_vote"},
}


def _tiny_tuning(root: Path, model: str, suffix: str = "") -> None:
    """Write a tuning_<model><suffix>.json with tiny params so exports stay fast."""
    payload = {
        "model": model,
        "mirror_augment": bool(suffix),
        "trials": 1,
        "seed": 0,
        "folds": 2,
        "best_value": 0.5,
        "best_params": TINY_PARAMS[model],
    }
    (root / f"tuning_{model}{suffix}.json").write_text(json.dumps(payload), encoding="utf-8")


def _fit_tiny_mlp() -> MLPModel:
    rng = np.random.default_rng(0)
    model = MLPModel(hidden=8, epochs=2, batch_size=8, lr=1e-3, seed=0)
    sequences = [rng.normal(size=(4, 21, 3)) for _ in range(6)]
    model.fit(sequences, [0, 1, 2, 0, 1, 2])
    return model


def test_artifact_roundtrip_preserves_predictions(tmp_path: Path) -> None:
    model = _fit_tiny_mlp()
    rng = np.random.default_rng(1)
    sequences = [rng.normal(size=(4, 21, 3)) for _ in range(3)]
    before = [model.predict(sequence) for sequence in sequences]

    config = save_artifact(model, tmp_path / "artifact", {"metrics": {"test_macro_top1": 0.5}})
    loaded, loaded_config = load_artifact(tmp_path / "artifact")

    assert [loaded.predict(sequence) for sequence in sequences] == before
    assert config["model"] == "mlp"
    assert config["features"] == "plain"
    assert loaded_config["metrics"]["test_macro_top1"] == 0.5


def test_gru_motion_artifact_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    model = GRUMotionModel(hidden=8, epochs=2, batch_size=8, lr=1e-3, seed=0)
    sequences = [rng.normal(size=(4, 65)) for _ in range(6)]
    model.fit(sequences, [0, 1, 2, 0, 1, 2])
    before = [model.predict(sequence) for sequence in sequences]

    config = save_artifact(model, tmp_path / "artifact", {})
    loaded, _ = load_artifact(tmp_path / "artifact")

    assert [loaded.predict(sequence) for sequence in sequences] == before
    assert config["model"] == "gru_motion"
    assert config["features"] == "plain_motion"
    assert config["input_size"] == 65
    assert config["aggregation"] == "last_hidden"


def test_histgb_artifact_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    model = build_model("histgb", seed=0, **TINY_PARAMS["histgb"])
    sequences = [rng.normal(size=(4, 21, 3)) for _ in range(6)]
    model.fit(sequences, [0, 1, 2, 0, 1, 2])
    before = [model.predict(sequence) for sequence in sequences]

    config = save_artifact(model, tmp_path / "artifact", {})
    loaded, _ = load_artifact(tmp_path / "artifact")

    assert [loaded.predict(sequence) for sequence in sequences] == before
    assert config["model"] == "histgb"
    assert config["framework"] == "sklearn"
    assert config["weights_file"] == "model.joblib"
    assert (tmp_path / "artifact" / "model.joblib").exists()


def test_save_artifact_rejects_unsupported_models(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No artifact format"):
        save_artifact(ChanceModel(), tmp_path / "artifact", {})


def test_load_artifact_rejects_unknown_model(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "config.json").write_text(json.dumps({"model": "logreg"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported artifact model"):
        load_artifact(artifact)


@pytest.mark.parametrize("model", ["mlp", "gru", "gru_motion", "histgb"])
def test_export_fits_scores_once_and_writes_the_artifact(tmp_path: Path, model: str) -> None:
    write_synthetic_dataset(tmp_path, letters="ABCDE", n_frames=3)
    _tiny_tuning(tmp_path, model)

    assert main(["--root", str(tmp_path), "--model", model]) == 0

    artifact = tmp_path / "export" / model
    config = json.loads((artifact / "config.json").read_text(encoding="utf-8"))
    assert config["model"] == model
    assert config["hyperparameters"] == TINY_PARAMS[model]
    for key, value in EXPECTED_CONTRACT[model].items():
        assert config[key] == value
    assert 0.0 <= config["metrics"]["test_macro_top1"] <= 1.0
    assert config["metrics"]["test_samples"] == 15  # 3 test signers x 5 letters
    assert (artifact / config["weights_file"]).exists()
    assert "macro top-1" in (artifact / "README.md").read_text(encoding="utf-8")

    # The sealed test split was scored exactly once: a re-run is blocked.
    with pytest.raises(RuntimeError, match="already scored"):
        main(["--root", str(tmp_path), "--model", model])


def test_export_requires_a_tuning_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="just tune mlp"):
        main(["--root", str(tmp_path), "--model", "mlp"])


def test_export_rejects_unsupported_models_before_any_scoring(tmp_path: Path) -> None:
    """An unsupported model fails at parsing, before any fit or test scoring."""
    with pytest.raises(SystemExit):
        main(["--root", str(tmp_path), "--model", "logreg"])
    assert not (tmp_path / "test_scored.json").exists()


def test_upload_only_pushes_the_existing_artifact(tmp_path: Path, monkeypatch) -> None:
    write_synthetic_dataset(tmp_path, letters="ABCDE", n_frames=3)
    _tiny_tuning(tmp_path, "mlp")
    assert main(["--root", str(tmp_path), "--model", "mlp"]) == 0

    calls: dict[str, list[dict]] = {"create_repo": [], "upload_folder": []}

    class FakeApi:
        def create_repo(self, **kwargs) -> None:
            calls["create_repo"].append(kwargs)

        def upload_folder(self, **kwargs) -> None:
            calls["upload_folder"].append(kwargs)

    monkeypatch.setattr("signpy.bench.export.HfApi", FakeApi)
    assert (
        main(
            [
                "--root",
                str(tmp_path),
                "--model",
                "mlp",
                "--repo-id",
                "vlemeur/signpy-mlp",
                "--upload-only",
            ]
        )
        == 0
    )
    assert calls["create_repo"][0]["repo_id"] == "vlemeur/signpy-mlp"
    assert calls["create_repo"][0]["exist_ok"] is True
    assert calls["upload_folder"][0]["repo_id"] == "vlemeur/signpy-mlp"
    assert calls["upload_folder"][0]["repo_type"] == "model"


def test_upload_only_without_artifact_returns_1(tmp_path: Path) -> None:
    assert (
        main(["--root", str(tmp_path), "--model", "mlp", "--repo-id", "x/y", "--upload-only"]) == 1
    )


def test_export_mirror_augment_uses_its_own_file_artifact_and_guard(tmp_path: Path) -> None:
    """Augment export: doubled fit pool, raw test, variant-keyed one-shot guard."""
    write_synthetic_dataset(tmp_path, letters="ABCDE", n_frames=3)
    _tiny_tuning(tmp_path, "mlp", suffix="_augment")

    assert main(["--root", str(tmp_path), "--model", "mlp", "--mirror-augment"]) == 0

    artifact = tmp_path / "export" / "mlp_augment"
    config = json.loads((artifact / "config.json").read_text(encoding="utf-8"))
    assert config["mirror_augment"] is True
    assert config["hyperparameters"] == TINY_PARAMS["mlp"]
    assert "mirror augmentation" in config["trained_on"]
    # The fit pool is doubled: 15 pool signers (12 train + 3 validation) x 5 letters x 2.
    assert config["fit_clips"] == 2 * 15 * 5
    assert config["metrics"]["test_samples"] == 15  # raw test clips, not augmented
    assert "mirror augmentation" in (artifact / "README.md").read_text(encoding="utf-8")
    assert not (tmp_path / "export" / "mlp").exists()

    # The once-only guard is keyed by variant: mlp-augment is recorded, raw mlp is not.
    marker = json.loads((tmp_path / "test_scored.json").read_text(encoding="utf-8"))
    fingerprint = next(iter(marker))
    assert set(marker[fingerprint]) == {"mlp-augment"}
    with pytest.raises(RuntimeError, match="already scored"):
        main(["--root", str(tmp_path), "--model", "mlp", "--mirror-augment"])

    # The raw variant keeps its own single shot on the same dataset.
    _tiny_tuning(tmp_path, "mlp")
    assert main(["--root", str(tmp_path), "--model", "mlp"]) == 0
