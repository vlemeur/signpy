# reports — LSF fingerspelling benchmark

Reports of the fingerspelling (dactylologie) benchmark on the LSF alphabet.
**Every number cites its bench and its split.** No number here is a claim of
LSF recognition: the scope is the alphabet, and spelled words only if the CTC
approach ships with an evaluation.

## Evaluated approaches

| Name | Approach |
|---|---|
| `chance` | uniform random letter (baseline) |
| `prototype` | per-letter mean prototype, nearest neighbor, majority vote |
| `mlp` | PyTorch MLP (`nn.Sequential`) on a single frame |
| `gru` | PyTorch GRU (`nn.GRU` + linear head) over the whole chunk |

`mlp` and `gru` require the `torch` extra.

## Contents

| File | Role |
|---|---|
| `synthetic_smoke.md` | SYNTHETIC smoke run (corpus generated offline by `signpy.bench.synth`): validates the pipeline end to end. **Not evaluation results.** |
| `sources.md` | Public list of YouTube sources + credits, TDM exception, opt-out. |
| `validation.md` | Results of the four approaches on the validation split (tuning on validation only). |
| `test.md` | Single scoring of the test split for the four approaches. |

Each run overwrites the previous report: we iterate, we do not stack versions.

## Regenerate

```sh
# Tuning: validation only (mlp/gru need the torch extra)
uv run --locked --extra torch python -m signpy.bench --root data --split validation \
    --models chance prototype mlp gru --bench validation --report reports/validation.md

# Test: once per final approach (guard in signpy/bench/run.py)
uv run --locked --extra torch python -m signpy.bench --root data --split test \
    --models chance prototype mlp gru --bench test --report reports/test.md
```

The guard `data/test_scored.json` (not committed) blocks any second test
scoring of the same approach on the same manifest.

## CTC (spelled words) — next

Not shipped: the CTC approach is only allowed after the test scoring of the
four approaches above. Planned: CTC over landmark sequences, CER metric
(`signpy.bench.metrics.cer`), same single-test-scoring guard.
