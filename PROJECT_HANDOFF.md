# NeuBERT project handoff

CSC 5887 · Minh Ho-Hoang, Carson Neubert, and Visruth · December 2, 2026

We’re testing whether spelling augmentation helps DistilBERT detect toxic game chat when words are altered, while preserving performance on ordinary chat. Minh prepared the match-grouped splits and completed the baseline run on original messages. The next milestone is to train the augmented model under the same conditions. After both checkpoints are fixed, we can run the held-out comparison.

## What is ready

| Dataset | Train | Validation | Test | Match grouping |
| --- | ---: | ---: | ---: | --- |
| CONDA · Dota 2 | 25,121 | 5,383 | 5,383 | `matchId` |
| L2DTnH · League of Legends | 10,522 | 2,266 | 2,267 | `chatlog_id` |
| **Total** | **35,643** | **7,649** | **7,650** | |

- [dataprep.ipynb](dataprep.ipynb) builds the six shared CSVs in `data/processed/` using seed 42. It splits each game independently at about 70/15/15, with zero match overlap. The CSVs preserve the original chat text, include both labels in every split, and use `message_id`, `match_id`, `game`, `text`, and `label`.
- CONDA pools the labeled train and validation releases and maps explicit and implicit toxicity to 1 and action and other to 0. It excludes eight blank utterances and the unlabeled public test release. League uses the released binary labels and excludes 116 rows with no chatlog ID, including five blank messages. The two datasets use different annotation policies, so keep game-level results visible.
- [baseline.ipynb](baseline.ipynb) combines the two training splits and the two validation splits. Only message text goes into the tokenizer. The baseline completed two epochs on a Colab Tesla T4 and selected epoch 2 (`checkpoint-4456`) by overall validation macro F1. The saved model and tokenizer reloaded successfully and produced toxicity probabilities. The [executed notebook](artifacts/baseline/baseline-executed.ipynb) contains the full run outputs.

### Baseline validation results

These results are from original validation messages at the fixed 0.5 toxicity threshold. The test CSVs are reserved for the final comparison.

| Game | Validation rows | Macro F1 | Toxic precision | Toxic recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 7,649 | 0.9002 | 86.56% | 80.08% | 2.44% |
| Dota 2 | 5,383 | 0.9130 | 89.04% | 82.92% | 2.47% |
| League | 2,266 | 0.8324 | 73.51% | 65.70% | 2.38% |

## Get set up

1. Get the current notebooks and processed CSVs from Minh. To regenerate the CSVs, run `dataprep.ipynb` from the repo root with the original dataset files in `data/`.
2. Get `neubert-baseline.zip` from Minh and extract it. The bundle should contain `best_model/` with the model and tokenizer, `run_config.json`, and `validation_metrics.csv`. Use `best_model/` when a task needs the trained baseline.
3. For GPU training, use a Colab GPU kernel with the processed CSVs available. Reuse the configuration cell in `baseline.ipynb`. Run a smoke test first, then start the full run. Save each run’s artifacts outside the temporary Colab runtime.

## Remaining work

### Implement spelling augmentation and train the second model

This work can start immediately. Put the spelling rules in a reusable Python module and use them in an augmented training notebook.

1. Use a dedicated seeded random generator and a 50% chance of attempting augmentation on each training message, independently of its label. Alter at most one eligible alphabetic word of three or more letters. This includes three-letter acronyms such as `kys`. Protect negations such as `not` and `never`, and keep the original message when the selected rule has no eligible word.
2. Start with character substitutions such as `trash` → `tr4sh` and inserted punctuation such as `t.r.a.s.h.`. Reserve spacing changes and adjacent-letter typos for the robustness evaluation. Review examples from both labels for readability and meaning. Save attempted and actual change counts by game, label, and rule.
3. Build the augmented training input from a copy of the shared training rows. Replace selected text and keep one input per source row with its original message ID and label. Use the original validation texts. Initialize from the same pinned pretrained `distilbert/distilbert-base-uncased` revision as the baseline and use seed 42, 128 max tokens, batch size 16, learning rate `2e-5`, AdamW, and two epochs. Keep the same split membership and scheduled optimizer steps.
4. Select the augmented checkpoint by overall validation macro F1 at the same 0.5 threshold. Save the model and tokenizer, run configuration, validation metrics, training time, and augmentation counts. Verify that the saved checkpoint reloads.

### Build the evaluation in parallel

Build and smoke-test the evaluation code with validation or toy examples while training is underway. Run it on the test CSVs once both checkpoints and evaluation rules are fixed.

- Score both models on exactly the same clean messages and the same fixed altered versions. Use a recorded seed and retain each row’s message ID, game, label, alteration type, and whether the alteration changed its text.
- Report clean results, training-style alterations, and held-out spelling alterations. Show overall and per-game macro F1, toxic precision and recall, and false-positive rate. Report inference time under the same hardware and batch settings, plus alteration coverage and scores on the changed examples alone.
- Compare augmented minus baseline results and review false positives and false negatives. Check whether League’s lower baseline toxic recall persists and whether any robustness gains come with more false positives on clean chat. Describe the altered texts as controlled stress tests.
- For the calibration analysis in the proposal, report Brier scores and reliability plots. Fit any temperature scaling or threshold adjustment on a reserved portion of validation after checkpoint selection, and keep the primary 0.5-threshold comparison visible.

### Finish the report and demo

Start the methods section and demo layout now using the completed baseline. After evaluation, add the side-by-side results, error examples, and limitations. Build a small chat demo showing both models’ scores for the same original and altered inputs. Present the scores as uncertain predictions.

The final handoff should include both checkpoints and configs, reproducible data prep and training notebooks, reusable spelling rules, evaluation code and results, the report, and the demo. Prioritize the two DistilBERT runs and their controlled comparison before adding extra models or seeds.
