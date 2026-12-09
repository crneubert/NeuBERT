# NeuBERT

Minh Ho-Hoang, Carson Neubert, Visruth

`model.py` trains clean and spelling-augmented classifiers on the shared match-grouped splits. It uses the baseline configuration from `PROJECT_HANDOFF.md`, and compares DistilBERT with ModernBERT using the same data and training settings. The original baseline checkpoint is not included in this repository; a clean run recreates it rather than reproducing its exact weights.

Run from the repository root with `uv` and a GPU:

```sh
uv run model.py train --architecture distilbert --smoke
uv run model.py train --architecture distilbert
uv run model.py train --architecture distilbert --augmented
uv run model.py train --architecture modernbert
uv run model.py train --architecture modernbert --augmented
uv run model.py evaluate --split val
uv run model.py evaluate --split test
uv run model.py demo --text "example chat message"
```

The augmented runs replace up to one word in each selected training message; validation remains unaltered. Evaluation applies the same seeded alterations to every model. `lookalike` and `punctuation` are training-style rules; `spacing` and `swap` are held-out stress tests. Results, predictions, error rows, calibration plots, examples, and checkpoints are written under `results/`. Scores are uncertain predictions. Test data should only be evaluated after the models and evaluation rules are fixed.

To reproduce the ModernBERT validation sweep, run `sh sweep.sh <seed>` for seeds 42, 43, and 44 on a GPU. It tries four learning-rate/warmup settings for four epochs each and records per-epoch history under `results/tuning/`. The sweep uses only the training and validation splits.

Aggregate metrics, run configurations, learning curves, and calibration plots are versioned. Model weights, per-message predictions, and error exports remain local under `results/`.
