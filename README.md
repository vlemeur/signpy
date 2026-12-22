# signpy

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/vlemeur/signpy/actions/workflows/ci.yaml/badge.svg)](https://github.com/vlemeur/signpy/actions/workflows/ci.yaml)

Real-time recognition of the LSF manual alphabet (dactylologie) from your
webcam. A Gradio app runs MediaPipe hand detection in the browser and
predicts the signed letter continuously — no button, no recording step.

**Live demo**: https://huggingface.co/spaces/vlemeur/signpy

**Status**: working recognition model, evaluated on a small signer pool —
0.80 macro top-1 in leave-one-signer-out tuning, 0.58 on a sealed test split
of 78 clips from 3 unseen signers. Expect lower accuracy on unseen signers,
especially left-handed ones. Details, protocol and limitations:
[PROTOCOL.md](PROTOCOL.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and [just](https://github.com/casey/just):

```sh
just setup          # install dependencies + git hooks
just run            # http://localhost:7860
```

The recognition model is downloaded from Hugging Face
([`vlemeur/signpy-mlp`](https://huggingface.co/vlemeur/signpy-mlp)) on first
use and cached afterwards. To serve another model or a local export:

```sh
SIGNPY_MODEL_REPO=data/export/mlp_augment just run     # local artifact
SIGNPY_MODEL_REPO=<user>/<repo> just run                # another HF repo
```

## Using the app

1. Allow camera access, then hold one hand in view and sign a letter.
2. The predicted letter updates continuously, with the top-5 candidates and
   their scores, next to a reference drawing of each letter.
3. Tips for better predictions: keep the hand large in the frame (at least
   ~10 % of the width), in good light, and sign clearly — small or backlit
   hands are the main source of errors.

Hand detection runs in the browser (MediaPipe Tasks Vision, loaded from CDN
on first use and cached by the browser); only the prediction model is
downloaded from Hugging Face.

## Dataset

A manually annotated dataset of the LSF alphabet is maintained in `data/`:
`annotations.csv` (per-letter time intervals, verified frame by frame),
`urls.txt` (frozen source list) and `files.csv` (download filename mapping)
are tracked in git; the videos themselves stay local. QA tools live in
`scripts/`.

Training, tuning, evaluation protocol and results are documented in
[PROTOCOL.md](PROTOCOL.md).

## Development

```sh
just check          # lint gate (prek: ruff, ty, hooks)
just test           # offline test suite
just all            # everything
```

## License

MIT — see [LICENSE](LICENSE). Reference alphabet drawings in
`signpy/static/lsf_alphabet/` are public domain (see
`signpy/static/lsf_alphabet/CREDITS.md`).
