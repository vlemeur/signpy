"""Export the final tuned model as a Hugging Face-ready artifact.

The exported model is the one the app serves: it is fitted on the tuning pool
(train + validation signers) with the best hyperparameters of
``<root>/tuning_<model>.json``, then scored **once** on the sealed test split
under the same once-only guard as ``python -m signpy.bench`` (marker
``<root>/test_scored.json``). The artifact directory ``<root>/export/<model>/``
holds ``config.json`` (architecture, hyperparameters, metrics), ``model.pt``
(torch state dict) and a ``README.md`` model card, ready for the Hub.

The test scoring is one-shot: run the export deliberately, not to iterate.
Only models with an artifact format are accepted (currently ``mlp``; see
``signpy.bench.artifact.SUPPORTED_MODELS``), so an unsupported model fails
before any fitting or test scoring.

Usage (user-run)::

    uv run --locked python -m signpy.bench.export --model mlp
    uv run --locked python -m signpy.bench.export --model mlp --mirror-augment
    uv run --locked python -m signpy.bench.export --model mlp \
        --repo-id vlemeur/signpy-mlp --upload-only   # push the existing artifact
    just export mlp      # fit + score once + write data/export/mlp/
    just publish mlp     # upload data/export/mlp/ to the Hub (needs HF_TOKEN)

With ``--mirror-augment`` the final model is fitted on the tuning pool doubled
with mirrored twins (``mirror_augment``), reads ``tuning_<model>_augment.json``,
writes ``export/<model>_augment/``, and is scored once on the **raw** test
split under the variant key ``<model>-augment`` in the once-only marker.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from signpy.bench.artifact import CONFIG_NAME, SUPPORTED_MODELS, save_artifact
from signpy.bench.dataset import load_dataset, mirror_augment, split_samples
from signpy.bench.models import build_model
from signpy.bench.run import (
    assert_test_not_scored,
    dataset_fingerprint,
    evaluate_model,
    record_test_scoring,
)
from signpy.bench.splits import SPLIT_TEST, assign_splits, validate_split_counts
from signpy.bench.tune import prepare_clips, tuning_pool


def load_best_params(
    root: Path, model: str, mirror_augment: bool = False
) -> tuple[dict[str, Any], float]:
    """Return ``(best_params, best_loso_value)`` from the model's tuning file."""
    suffix = "_augment" if mirror_augment else ""
    path = root / f"tuning_{model}{suffix}.json"
    if not path.exists():
        msg = f"No tuning file {path}; run `just tune {model}` first."
        raise ValueError(msg)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["best_params"], float(payload["best_value"])


def render_model_card(config: dict[str, Any]) -> str:
    """Render the README.md model card of an exported artifact."""
    metrics = config.get("metrics", {})
    framework = config.get("framework")
    if framework == "sklearn":
        architecture = (
            f"scikit-learn `{config['model']}` (sklearn {config.get('sklearn_version', '?')}), "
            "one prediction per frame"
        )
    elif config["model"] == "mlp":
        architecture = (
            f"PyTorch MLP `{config['input_size']}` -> {config['hidden']} (ReLU) "
            f"-> {config['num_classes']} logits, one prediction per frame"
        )
    else:
        architecture = (
            f"PyTorch GRU ({config['input_size']} inputs, hidden {config['hidden']}) "
            f"+ linear head -> {config['num_classes']} logits"
        )
    if config.get("features") == "plain_motion":
        preprocessing = (
            "each frame is normalized with `normalize_hand_plain` and extended with the 2D "
            "wrist trajectory (`motion_features`), exactly as during training"
        )
    else:
        preprocessing = (
            "each frame is normalized with `normalize_hand_plain` (wrist-relative, "
            "scale-normalized), exactly as during training"
        )
    aggregation = {
        "majority_vote": "majority vote over the per-frame predictions",
        "last_hidden": "linear head on the last hidden state of the clip",
    }.get(str(config.get("aggregation")), str(config.get("aggregation")))
    limitations = ["26 letters of the LSF alphabet."]
    if config.get("aggregation") == "majority_vote":
        limitations.append(
            "frames are classified independently, so letters defined by their motion (J, Z) "
            "are not modeled."
        )
    if framework == "sklearn":
        limitations.append(
            "the weights are a pickled estimator: only download this artifact from trusted repos."
        )
    limitations.append("evaluated on a small signer pool; expect lower scores on unseen signers.")

    lines = [
        f"# {config['model']}",
        "",
        "LSF fingerspelling (dactylologie) letter recognition from MediaPipe hand",
        "landmarks, exported from the [signpy](https://github.com/vlemeur/signpy) benchmark.",
        "",
        "## Model",
        "",
        f"- Architecture: {architecture}.",
        f"- Clip prediction: {aggregation}.",
        f"- Preprocessing: {preprocessing}.",
        f"- Hyperparameters: `{json.dumps(config.get('hyperparameters', {}))}` "
        f"(seed {config.get('seed')}).",
        f"- Fitted on: {config.get('trained_on')}.",
        "",
        "## Evaluation",
        "",
        "| split | metric | value |",
        "|---|---|---|",
    ]
    if "loso_macro_top1" in metrics:
        lines.append(
            f"| validation signers (leave-one-signer-out tuning) | macro top-1 "
            f"| {metrics['loso_macro_top1']:.3f} |"
        )
    if "test_macro_top1" in metrics:
        lines.append(
            f"| sealed test split (scored once, {metrics.get('test_samples', '?')} clips) "
            f"| macro top-1 | {metrics['test_macro_top1']:.3f} |"
        )
        lines.append(
            f"| sealed test split | top-1 | {metrics.get('test_top1', float('nan')):.3f} |"
        )
    lines += [
        "",
        "All tuning happened on train + validation signers only; the test split was",
        "scored a single time with the frozen hyperparameters (see the signpy protocol).",
        "",
        "## Usage",
        "",
        "```python",
        "from signpy.app.model import load_predictor",
        "",
        f'predictor = load_predictor("{config.get("repo_id") or "<repo-id>"}")',
        "letter = predictor.predict(frames)  # raw (n_frames, 21, 3) landmarks",
        "```",
        "",
        "## Limitations",
        "",
    ]
    lines += [f"- {limitation}" for limitation in limitations]
    lines.append("")
    return "\n".join(lines)


def push_to_hub(directory: Path, repo_id: str) -> None:
    """Upload an artifact directory to the HF Hub (requires ``HF_TOKEN``).

    The repo is created if missing, public (``private=False``); its visibility
    can be changed later in the HF settings.
    """
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(directory),
        repo_id=repo_id,
        repo_type="model",
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: export the final model, or upload an existing artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(SUPPORTED_MODELS))
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repo-id", default=None, help="HF repo id, used with --upload-only")
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="upload the existing <root>/export/<model>/ artifact instead of re-fitting",
    )
    parser.add_argument("--force", action="store_true", help="override the test scored-once guard")
    parser.add_argument(
        "--mirror-augment",
        action="store_true",
        help="fit on each pool clip plus its mirrored twin; reads tuning_<model>_augment.json, "
        "writes export/<model>_augment/, scores the raw test split once under the "
        "variant key <model>-augment",
    )
    args = parser.parse_args(argv)
    variant = f"{args.model}-augment" if args.mirror_augment else args.model
    artifact = (
        args.root / "export" / (f"{args.model}_augment" if args.mirror_augment else args.model)
    )

    if args.upload_only:
        if not args.repo_id:
            parser.error("--upload-only requires --repo-id")
        if not (artifact / CONFIG_NAME).exists():
            print(f"no artifact in {artifact}; run `just export {args.model}` first")
            return 1
        push_to_hub(artifact, args.repo_id)
        print(f"uploaded {artifact} to https://huggingface.co/{args.repo_id}")
        return 0

    best_params, best_loso = load_best_params(args.root, args.model, args.mirror_augment)
    samples = load_dataset(args.root / "annotations.csv", args.root / "landmarks")
    assignment = assign_splits({sample.signer for sample in samples})
    validate_split_counts(assignment)
    pool = tuning_pool(samples)
    if args.mirror_augment:
        pool = mirror_augment(pool)
    test = split_samples(samples, SPLIT_TEST)
    fingerprint = dataset_fingerprint(args.root / "annotations.csv", args.root / "landmarks")
    # Checked before any fitting, so a blocked run never trains anything.
    assert_test_not_scored(args.root, fingerprint, [variant], args.force)

    clips = prepare_clips(pool, args.model)
    fitted = build_model(args.model, seed=args.seed, **best_params)
    fitted.fit([clip.features for clip in clips], [clip.label for clip in clips])
    # The sealed test split is always scored raw: augmentation is training-only.
    result = evaluate_model(fitted, test, bench=f"export-{variant}", split=SPLIT_TEST)
    record_test_scoring(args.root, fingerprint, [variant], f"export-{variant}")

    trained_on = "train + validation signers (the tuning pool)"
    if args.mirror_augment:
        trained_on += ", with mirror augmentation (each clip fitted with its horizontal twin)"
    metadata = {
        "hyperparameters": best_params,
        "seed": args.seed,
        "repo_id": args.repo_id,
        "mirror_augment": args.mirror_augment,
        "fit_clips": len(clips),
        "trained_on": trained_on,
        "metrics": {
            "loso_macro_top1": best_loso,
            "test_macro_top1": result.macro,
            "test_top1": result.top1,
            "test_samples": result.n_samples,
        },
    }
    config = save_artifact(fitted, artifact, metadata)
    (artifact / "README.md").write_text(render_model_card(config), encoding="utf-8")

    print(f"fitted {variant} on {len(clips)} pool clips with {best_params}")
    print(f"test macro top-1 (scored once): {result.macro:.3f} on {result.n_samples} clips")
    print(f"artifact written to {artifact}")
    if args.repo_id:
        flag = " --mirror-augment" if args.mirror_augment else ""
        print(
            f"next: uv run --locked python -m signpy.bench.export --model {args.model}{flag} "
            f"--repo-id {args.repo_id} --upload-only"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
