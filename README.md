# signpy

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/vlemeur/signpy/actions/workflows/ci.yaml/badge.svg)](https://github.com/vlemeur/signpy/actions/workflows/ci.yaml)

> Hand-sign capture and scoring for the French sign-language (LSF) alphabet,
> with a live Streamlit application.

**Status: work in progress.** The application is functional: it captures hand
signs from the webcam (or imported videos and images), normalizes hand
landmarks, and scores them against recorded reference gestures — static poses
and dynamic movements.

A benchmark pipeline for the LSF alphabet (dactylologie) is now in place:
frozen signer-level splits (`signpy/bench/splits.py`), a MediaPipe Hand Landmarker
extraction pipeline (Tasks API, hands only, `signpy/bench/extract.py`), baselines
M0–M3 (`signpy/bench/models.py`, metrics via scikit-learn/jiwer) and a bench runner with a
test-scored-once guard (`signpy/bench/run.py`), see `reports/`; the local protocol
note lives in `data/decisions.md` (local, not committed). The data collection is a manual step (`scripts/`), so no model
has been evaluated on real held-out data yet — the numbers in
`reports/synthetic_smoke.md` come from a synthetic corpus and only validate
the pipeline. No recognition capability is claimed: the scope is the
alphabet, and spelled words only if the gated M4 (CTC) ships with an
evaluation.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just) —
Python 3.14 is installed automatically by `uv sync`:

```sh
just setup          # install dependencies + git hooks
just run            # http://localhost:8501
just docker         # same application in a container
