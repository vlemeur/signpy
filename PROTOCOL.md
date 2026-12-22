# Benchmark protocol

How the LSF fingerspelling recognizer is trained, tuned and evaluated — and
what the numbers actually mean. The short version for using the app is in
[README.md](README.md).

## Task and data

- **Task**: classify a short clip of hand landmarks into one of the 26 letters
  of the LSF manual alphabet (dactylologie).
- **Input**: MediaPipe hand landmarks, 21 points × (x, y, z) per frame.
- **Dataset**: 19 manually annotated videos (`data/annotations.csv`, one row
  per letter interval, verified frame by frame). Videos stay local; the
  annotation files are tracked in git.
- **Clips**: 494 letter clips total — 416 in the tuning pool (16 signers),
  78 in the sealed test split (3 signers).

### Splits are frozen by hash, not by performance

Each signer's split is a pure function of `sha256(signer_name) % 100`, with
thresholds frozen before the first training run (75 / 85 → 13 train /
3 validation / 3 test signers). Consequences:

- No cherry-picking: a split never depends on a metric.
- A video belongs to exactly one signer, so frames never leak across splits.
- Adding a signer never changes an existing signer's split.

## How a model works

The shipped model is `mlp` (with mirror augmentation, see below): a per-frame
MLP. In the live app the capture chain runs in the browser and only the
prediction runs on the server:

```mermaid
flowchart LR
    A["Webcam"] --> B["MediaPipe Tasks Vision<br/>in the browser, at video frame rate"]
    B --> C["Neon skeleton overlay<br/>drawn every frame"]
    B -->|"landmarks every 100 ms"| D["/api/predict<br/>rolling window of 10 frames, 1 s of history"]
    D --> E["Normalize + MLP per frame<br/>63 → hidden → 26 logits"]
    E --> F["Recency-weighted mean<br/>newest frame weighs 1, older 0.75× less"]
    F --> G["Letter + top-5 probabilities"]
```

- **Normalization** (`normalize_hand_plain`): translate so the wrist is at the
  origin and divide by hand size — invariant to position and scale. In-plane
  rotation is kept as-is: it carries sign information, and rotating on the
  noisy wrist-to-middle-MCP direction hurts cross-signer generalization.
- **MLP**: one hidden layer (width tuned), ReLU, linear head to 26 logits,
  trained with Adam + cross-entropy on individual frames.
- **Benchmark aggregation**: on evaluation clips, each frame votes for a
  letter and the clip prediction is the majority vote (ties broken to the
  lowest index).
- **Live aggregation**: the app averages per-frame probabilities over a
  rolling window of the last 10 frames (1 s of history at the 100 ms
  cadence) with exponential recency weighting — the newest frame weighs 1
  and each older frame 0.75× less — so a newly signed letter dominates the
  panel within ~0.3–1 s while ambiguous poses stay smoothed. The window
  clears after 6 consecutive hand-less frames (600 ms), and the first
  prediction appears after 3 frames (300 ms). The camera auto-starts on page
  load; the skeleton overlay is drawn in the browser at video frame rate, so
  it never lags behind the hand.

Other architectures in the benchmark (`signpy/bench/models.py`): `chance`,
`prototype`, `logreg`, `randomforest`, `histgb` (frame-level baselines),
`gru` (sequence model on normalized landmarks), `gru_motion` (GRU + wrist
trajectory features).

## Training and tuning protocol

```mermaid
flowchart TD
    A["19 annotated videos"] --> B["Hash-frozen signer splits<br/>13 train / 3 validation / 3 test"]
    B --> C["Tuning pool<br/>train + validation, 416 clips, 16 signers"]
    B --> Z["Sealed test split<br/>78 clips, 3 signers"]
    C --> D{"Mirror augmentation?"}
    D -->|"no"| E["Optuna study signpy-mlp<br/>330 trials"]
    D -->|"yes"| F["Pool doubled with horizontal twins<br/>832 clips"]
    F --> G["Optuna study signpy-mlp-augment<br/>50 trials"]
    E --> H["Leave-one-signer-out CV<br/>16 folds per trial"]
    G --> H
    H --> I["BEST hyperparameters<br/>by mean macro top-1 across folds"]
    I --> J["Final fit on the whole pool<br/>+ mirror twins if augment"]
    J --> K["ONE-SHOT scoring<br/>on the sealed test split"]
    K --> L["Export config.json + model.pt<br/>→ Hugging Face → Gradio app"]
    Z --> K
```

1. **Tuning pool only**: the test split is never loaded during tuning. Each
   Optuna trial is evaluated with leave-one-signer-out cross-validation over
   the pool: fit on 15 signers, score on the held-out one, repeat for all 16
   signers; the trial objective is the **mean macro top-1 across folds**
   (macro = mean of per-letter accuracies, so frequent letters cannot dominate).
2. **Best hyperparameters** are selected on this pool score only.
3. **Final fit**: the winning configuration is refit on the entire pool
   (train + validation signers).
4. **One-shot test**: the frozen model is scored exactly once on the sealed
   test split. Every scoring is recorded in `data/test_scored.json` under a
   variant key (`mlp`, `mlp-augment`, `gru_motion`, …) with a fingerprint of
   the export — re-scoring a variant is visible, not silent.
5. **Export**: `config.json` (architecture, hyperparameters, metrics,
   preprocessing) + `model.pt` (weights), published to Hugging Face and loaded
   by the app (`signpy/app/model.py`).

All trials are tracked twice: Optuna studies in `data/optuna.db`
(`signpy-<model>`, `signpy-<model>-augment`) and one MLflow run per trial in
`data/mlflow.db` (hyperparameters, per-fold scores, mean objective).

User-run commands:

```sh
just tune mlp 30                      # run or resume a study
just tune mlp 30 0 --mirror-augment   # augment variant (jobs 0 = all cores)
just export mlp --mirror-augment      # fit best params, score test once, export
just publish mlp vlemeur/signpy-mlp --mirror-augment   # upload to Hugging Face
just mlflow-ui                        # http://localhost:5000
just figures                          # regenerate assets/tuning_parameters.png
```

## Mirror augmentation

Sign languages are chiral: a left-hand and a right-hand production of the same
letter are mirror images. The dataset is mostly right-handed, so we tested
whether doubling the pool with horizontally mirrored twins (x → 1 − x, label
and signer preserved, twins kept in the same CV fold) helps.

**Verdict: yes on the pool, inconclusive on the test.**

| evidence | raw mlp | mlp + mirror augment |
|---|---|---|
| best OF pool LOSO (Optuna) | 0.776 (330 trials) | **0.803** (50 trials) |
| multi-seed LOSO at frozen params | — | +3.5 ± 1.0 pt, wins 5/5 seeds |
| compute-matched control | 0.762 (98 epochs) | 0.799 (49 epochs) |
| sealed test macro top-1 (78 clips) | 0.603 | 0.577 |

The pool gain is real and reproducible; the test delta (≈ 2 clips) is within
noise. The augment model was kept because the pool evidence is strong and the
test difference is not significant — but the test split has now been scored
twice, which weakens its value as a fresh holdout for future variants.

## Results

Sealed test split (78 clips, 3 unseen signers), each variant scored once
unless noted:

| variant | pool LOSO macro top-1 | test macro top-1 |
|---|---|---|
| mlp (raw) | 0.776 | 0.603 |
| mlp + mirror augment (shipped) | 0.803 | 0.577 (2nd scoring of the split) |
| gru_motion | 0.750 | 0.564 |

Score distributions of every tuned model (all finished MLflow runs, best
trial marked; failed trials stay visible as points):

![Tuning trial scores by model](assets/model_scores.png)

The MLP variants are consistently strong across trials, while the GRU models
show high variance with a tail of failed trials — their best trials reach
comparable scores, but far less reliably. Hyperparameter and score
distributions of the MLP tuning trials:

![Optuna tuning trials — hyperparameter and score distributions](assets/tuning_parameters.png)

Regenerate both with `just figures` (reads `data/optuna.db` and
`data/mlflow.db`, seaborn).

Error analysis on the pool (out-of-fold predictions): worst letters are
T (0.50), Y (0.56), R (0.63); frequent confusions are T↔F, Y→J, K↔P, R↔U.
Motion letters J and Z absorb static poses (X→Z, G→Z, D→Z) — expected, since
the per-frame MLP has no temporal modeling. One pool video (`ove_ppxp8us`)
scores 0.19 in every configuration: it shows the smallest hand of the dataset
(≈ 5 % of frame width, 3.4× smaller than the reference videos) in a dim,
backlit scene.

## Reproducibility

- Every fit is seeded (`--seed`, default 0): same data order and same seed
  give bit-identical results.
- Measured sensitivity to dataset ordering: ≈ 1.4 pt on the pool score —
  real but small compared to the effects reported above.
- Optuna studies persist in `data/optuna.db`: rerunning a tuning command
  appends trials instead of starting over; finished MLflow runs are imported
  once into the study so earlier batches contribute to the best score.
- Heavy commands (tuning, export, upload) are user-run; tests are offline and
  fast (`uv run --locked pytest`).

## Limitations

- **Small signer pool**: 16 tuning signers, 3 test signers. Expect lower
  scores on unseen signers; the pool→test gap is partly a hand-scale gap
  (pool mean hand scale ≈ 0.17 of frame width vs ≈ 0.12 in test).
- **Chirality gap**: left-handed signers remain harder (minority-class gap
  narrowed from 17.7 to 13 pts with augmentation, not closed).
- **No temporal modeling in the shipped MLP**: motion letters (J, Z) are
  confused with static poses.
- **Test split burned**: scored twice (raw mlp, then mlp-augment). Treat it as
  a validation set for future experiments and collect fresh test signers
  before claiming new results.

## Deployment

The app is a custom FastAPI server (Gradio mounted as the page shell, MediaPipe
running in the browser), served by uvicorn on port 7860.

- **Hugging Face Spaces, Gradio SDK (free tier)**: the Space repository is
  assembled from the working tree by `space/publish.py` — entry point
  (`space/app.py`), Space card (`space/README.md`, `sdk: gradio`,
  `python_version: "3.14"`) and a minimal pinned `space/requirements.txt`
  (runtime deps only; training stack excluded). Publish with
  `just space-publish <hf-user>/<space>` after `uv run --locked hf auth login`.
  The upload goes through the Hub API (Xet handles binary files, no git
  involved) and mirrors the assembly exactly, deleting stale remote files.
  The Space runs on **ZeroGPU** hardware (CPU basic was not selectable on the
  account), which requires pinning `torch==2.13.0` — the newest
  ZeroGPU-supported version; the exported artifacts (trained under torch
  2.16.0) were verified to load and predict under 2.13.0 and 2.9.1. On
  Spaces, `main()` binds `0.0.0.0` (the `SPACE_ID` env var is set) and the
  model downloads from the public HF model repo at startup. Whether the SDK
  image supports Python 3.14 is unverified.
- **Docker SDK (paid on HF)**: `docker/` builds the same app; the Dockerfile
  already exposes port 7860.
- **Static hosting (GitHub Pages)**: possible only as a future ONNX export
  running fully client-side; not implemented.
