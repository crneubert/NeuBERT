# NeuBERT project handoff

CSC 5887 · Minh Ho-Hoang, Carson Neubert, and Visruth · December 16, 2026

The matched benchmark, ModernBERT tuning follow-up, and course presentation are complete. This handoff identifies the inputs and outputs to use for the final write-up. The [December 2 baseline handoff](https://github.com/crneubert/NeuBERT/blob/41ffcdd/PROJECT_HANDOFF.md) records the initial Colab work.

## Data used for the scored runs

| Dataset | Train | Validation | Test | Match key |
| --- | ---: | ---: | ---: | --- |
| CONDA · Dota 2 | 25,121 | 5,383 | 5,383 | `matchId` |
| L2DTnH · League of Legends | 10,522 | 2,266 | 2,267 | `chatlog_id` |
| **Total** | **35,643** | **7,649** | **7,650** | |

[Data prep at `41ffcdd`](https://github.com/crneubert/NeuBERT/tree/41ffcdd) created the seed-42 split in [data/processed](data/processed). [dataprep.ipynb](dataprep.ipynb) verifies match isolation and unique message IDs. Models pool the two games for training and receive only message text. Evaluation reports pooled and per-game scores.

The input CSVs match the audited releases after accounting for checkout line endings. CONDA uses [release `3fb9067`](https://github.com/usydnlp/CONDA/tree/3fb90675f881079c85c1de1f25df1bf8d521194f/data), maps explicit and implicit toxicity to toxic, and uses a custom holdout from the two labeled source files. League uses the English message file from [release `66929d1`](https://github.com/irdin-pekaric/esorics26_toxicity/tree/66929d13e455d529f99feee2819374a60ecd6ad9/model_creation/1_dataset) and excludes ungroupable rows. The earlier CPU pilot used a separate split.

## Run index

The original Colab T4 DistilBERT baseline selected epoch 2 at validation macro F1 0.9002. Its [executed notebook](artifacts/baseline/baseline-executed.ipynb) preserves the settings and outputs. The main comparison used a fresh original-only DistilBERT run.

The four matched runs used seed 42, 128 tokens, batch size 16, AdamW at `2e-5`, and two epochs on an NVIDIA L40. Each selected its checkpoint by overall clean validation macro F1 at threshold 0.50. [Training and evaluation code at `e803a07`](https://github.com/crneubert/NeuBERT/blob/e803a07/model.py) · [Environment](results/environment.txt)

| Run ID | Pair | Training input | Selected checkpoint | Config and validation output |
| --- | --- | --- | --- | --- |
| `distilbert-clean` | DistilBERT | Original | `checkpoint-4456` | [Config](results/distilbert-clean/run_config.json) · [Metrics](results/distilbert-clean/validation_metrics.csv) |
| `distilbert-augmented` | DistilBERT | Augmented | `checkpoint-4456` | [Config](results/distilbert-augmented/run_config.json) · [Metrics](results/distilbert-augmented/validation_metrics.csv) · [Edit counts](results/distilbert-augmented/augmentation_counts.csv) |
| `modernbert-clean` | ModernBERT | Original | `checkpoint-4456` | [Config](results/modernbert-clean/run_config.json) · [Metrics](results/modernbert-clean/validation_metrics.csv) |
| `modernbert-augmented` | ModernBERT | Augmented | `checkpoint-4456` | [Config](results/modernbert-augmented/run_config.json) · [Metrics](results/modernbert-augmented/validation_metrics.csv) · [Edit counts](results/modernbert-augmented/augmentation_counts.csv) |

The edit procedure attempted augmentation on 17,876 of 35,643 training messages (50.2%) and changed 14,053 (39.4%). All four models saw the same clean and seed-42 stress inputs at evaluation. The [README commands](README.md#reproduce-the-experiments) reproduce the shared training and scoring procedure.

| Evaluation | Artifact |
| --- | --- |
| Main test set, all rows and visibly changed rows | [Metrics](results/test_metrics.csv) · [Augmented minus original](results/test_augmentation_deltas.csv) · [Clean reliability plot](results/test_calibration.png) |
| Main validation set | [Metrics](results/val_metrics.csv) · [Augmented minus original](results/val_augmentation_deltas.csv) · [Clean reliability plot](results/val_calibration.png) |
| Twelve clean ModernBERT validation runs | [Sweep command](sweep.sh) · [Selected epochs and scores](results/tuning/sweep_summary.csv) · [Per-run configs and learning curves](results/tuning/) |
| Selected ModernBERT recipe on the already inspected test set | [Exploratory metrics](results/tuning/evaluation/test_metrics.csv) · [Clean reliability plot](results/tuning/evaluation/test_calibration.png) |

The run IDs for the sweep use `seed-<seed>/<recipe>` in `results/tuning/`. The selected recipe was `lr2-w10` for seeds 42, 43, and 44. The sweep trains on original text and selects by validation. Its follow-up uses the same test set as the four-model benchmark.

## Checkpoint handoff

The aggregate files and configs are versioned. The exact evaluated weights, per-message predictions, and error exports require a separate archive. A verified team archive location for the evaluated weights is pending. If the archive is available, restore each model and its matching tokenizer together:

```text
results/
  distilbert-clean/best_model/
  distilbert-augmented/best_model/
  modernbert-clean/best_model/
  modernbert-augmented/best_model/
```

The two DistilBERT directories are enough for the main demo. Restore all four for the original head-to-head evaluation. A fresh training run can regenerate checkpoints under these paths. Identify them as regenerated unless their hashes match the original artifacts. Preserve the checkpoint checksums, run configs, and archive location together when handing off the weights.

## Notes for using the saved results

- The augmentation comparison uses one training seed. The three-seed ModernBERT sweep varies the training seed for original-only models.
- Game-level score changes differ. The changed-only DistilBERT test delta for League letter swaps is negative even though the pooled test delta is positive. Exact repeated training text occurs in 28.4% of the test set. The existing duplicate analysis covers the original-only architecture comparison.
- The calibration artifacts describe raw probabilities. The fixed decision threshold is 0.50. Temperature scaling is future work.
- In `model.py`, the recorded `inference_seconds` field times tokenization and the prediction loop together. Treat the L40 timings as measurements of that code path for this run.
