# signpy

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/vlemeur/signpy/actions/workflows/ci.yaml/badge.svg)](https://github.com/vlemeur/signpy/actions/workflows/ci.yaml)

> Hand-sign capture and scoring for the French sign-language (LSF) alphabet,
> with a live Streamlit application.

**Status: work in progress.** The application is functional: it captures hand
signs from the webcam (or imported videos and images), normalizes hand
landmarks, and scores them against recorded reference gestures — static poses
and dynamic movements.

A manually annotated dataset of the LSF alphabet (dactylologie) is maintained
in `data/`: `annotations.csv` (per-letter time intervals, verified frame by
frame), `urls.txt` (frozen source list) and `files.csv` (download filename
mapping) are tracked in git; the videos themselves stay local. QA tools live in
`scripts/`. An evaluation pipeline will be rebuilt from scratch on this clean
dataset. No recognition capability is claimed: the scope is the alphabet, and
spelled words only if a future approach ships with an evaluation.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just) —
Python 3.14 is installed automatically by `uv sync`:

```sh
just setup          # install dependencies + git hooks
just run            # http://localhost:8501
just docker         # same application in a container
```

## Dataset (manual annotation)

Tracked in `data/`: `annotations.csv` (`video_id,title,letter,start_s,end_s`),
`urls.txt` (frozen source URLs), `files.csv` (filename → video_id). Videos stay
local in `data/videos/` (not committed). QA tools, user-run:

```sh
uv run --locked python scripts/cut_clips.py <video_id>                     # one clip per letter
uv run --locked --extra frames python scripts/extract_frames.py <video_id> # frame dump
```
