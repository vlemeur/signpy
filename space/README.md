---
title: SignPy — LSF Fingerspelling
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
python_version: "3.10"
short_description: Real-time LSF fingerspelling recognition from your webcam
tags:
  - sign-language
  - lsf
  - mediapipe
  - pytorch
models:
  - vlemeur/signpy-mlp
---

# SignPy — LSF Fingerspelling

Real-time recognition of the French sign-language (LSF) alphabet from your
webcam. MediaPipe hand landmarks run in your browser; a PyTorch MLP served by
this Space predicts the letter continuously, with the top-5 probabilities.

- Model: `vlemeur/signpy-mlp` (MLP, mirror-augmented training)
- Evaluation: macro top-1 **0.577** on a sealed 78-clip test split — see the
  [protocol](https://github.com/vlemeur/signpy/blob/main/PROTOCOL.md) for the
  full methodology and its limits (small signer pool).
- Source: [github.com/vlemeur/signpy](https://github.com/vlemeur/signpy)

No video leaves your browser: only hand landmarks are sent to the server.
