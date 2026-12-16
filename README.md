# NeuBERT

Minh Ho-Hoang, Carson Neubert, Visruth · CSC 5887

NeuBERT compares original-only and spelling-augmented DistilBERT and ModernBERT on match-disjoint Dota 2 and League of Legends chat. Lookalike substitutions and punctuation are used in training. Internal spacing and adjacent-letter swaps are withheld for evaluation.

- [Project handoff](PROJECT_HANDOFF.md) records the split, completed runs, artifact locations, and how to restore a checkpoint.
- [Experiment write-up](REPORT.md), [test metrics](results/test_metrics.csv), and [paired augmentation deltas](results/test_augmentation_deltas.csv) document the scored comparison.
- [Data preparation notebook](dataprep.ipynb), [training and evaluation CLI](model.py), and [spelling rules](augmentation.py) provide the implementation.

## Run the demo

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). From the repository root, restore the model and tokenizer as described in the [checkpoint handoff](PROJECT_HANDOFF.md#checkpoint-handoff), then run:

```sh
uv run --locked model.py demo --text "example chat message"
```

The demo prints toxicity scores for the original message and its lookalike variant from each installed checkpoint. It runs on CPU.

## Reproduce the experiments

The six prepared CSVs are in [data/processed](data/processed). Run [dataprep.ipynb](dataprep.ipynb) from the repository root to regenerate them from the source CSVs. Use a CUDA GPU for training. The original matched comparison ran on an NVIDIA L40. [Environment record](results/environment.txt)

```sh
uv run --locked model.py train --architecture distilbert --smoke
uv run --locked model.py train --architecture distilbert
uv run --locked model.py train --architecture distilbert --augmented
uv run --locked model.py train --architecture modernbert
uv run --locked model.py train --architecture modernbert --augmented
uv run --locked model.py evaluate --split val
```

With all four checkpoints installed and the comparison fixed, `uv run --locked model.py evaluate --split test` reproduces the held-out scoring procedure. Run an evaluation in a separate checkout if you want to preserve the checked-in metrics as files in your working tree. Evaluation writes metrics, per-message predictions, error rows, and calibration plots under `results/`.

To repeat the validation-only ModernBERT sweep, run `sh sweep.sh 42`, `sh sweep.sh 43`, and `sh sweep.sh 44` on a GPU. The four recipes run for four epochs each. [Sweep summary](results/tuning/sweep_summary.csv) · [Exploratory test follow-up](results/tuning/evaluation/test_metrics.csv)
