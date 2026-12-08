# signpy

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/vlemeur/signpy/actions/workflows/ci.yaml/badge.svg)](https://github.com/vlemeur/signpy/actions/workflows/ci.yaml)

> Hand-sign capture and scoring for the French sign-language (LSF) alphabet,
> with a live Streamlit application.

**Status: work in progress.** The application is functional: it captures hand
signs from the webcam (or imported videos and images), normalizes hand
landmarks, and scores them against recorded reference gestures — static poses
and dynamic movements. No trained recognition model yet: the next milestone is
a survey of datasets and approaches, then a first prototype evaluated on
public benchmarks.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just) —
Python 3.14 is installed automatically by `uv sync`:

```sh
just setup          # install dependencies + git hooks
just run            # http://localhost:8501
just docker         # same application in a container
