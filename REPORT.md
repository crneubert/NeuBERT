# Spelling augmentation for game-chat toxicity detection

Minh Ho-Hoang, Carson Neubert, Visruth

## Method

We trained binary classifiers on the shared match-grouped CONDA Dota 2 and L2DTnH League of Legends splits (35,643 train, 7,649 validation, 7,650 test messages). We pooled games for training and report each game separately because the datasets use different annotation policies. Only message text is passed to the tokenizer. Models use seed 42, 128 tokens, batch size 16, AdamW at 2e-5, and two epochs. The checkpoint with the best overall clean validation macro F1 at threshold 0.5 is selected. We trained clean and augmented versions of both DistilBERT and ModernBERT, using pinned pretrained revisions. The original DistilBERT checkpoint was unavailable, so the clean DistilBERT model is a new run under the handoff's settings. The original handoff reported 0.9002 validation macro F1; this run selected 0.8967.

For augmented training, each row independently has a 50% chance of an attempted alteration. One eligible word is selected for a lookalike substitution or punctuation insertion; labels and row identities are retained. A fixed list of negations, including “not” and “never”, and the dataset's `[SEPA]` marker are protected; the list does not cover every informal negation. The validation set is unchanged. Rules were inspected on examples from both labels and games. Counts and examples are saved with each augmented model.

After selecting the checkpoints, we scored identical clean and deterministically altered test messages with all models. Lookalike and punctuation changes use training-style rules. Spacing and adjacent-letter swaps were held out from training. These are controlled stress tests, not estimates of real-world attack frequencies. All scores use the fixed 0.5 threshold. No temperature or threshold was fitted. Predictions, changed-example results, per-game metrics, Brier scores, and reliability plots are in `results/`.

## Held-out results

Overall macro F1; higher is better:

| Model | Clean | Lookalike | Punctuation | Spacing | Swap |
| --- | ---: | ---: | ---: | ---: | ---: |
| DistilBERT clean | 0.8901 | 0.8443 | 0.8138 | 0.8333 | 0.8338 |
| DistilBERT augmented | 0.8881 | 0.8684 | 0.8626 | 0.8414 | 0.8392 |
| ModernBERT clean | 0.8879 | 0.8437 | 0.8141 | 0.8436 | 0.8398 |
| ModernBERT augmented | 0.8824 | 0.8675 | 0.8616 | 0.8494 | 0.8418 |

Augmentation improved lookalike macro F1 by 0.0241 for DistilBERT and 0.0238 for ModernBERT, and punctuation macro F1 by 0.0488 and 0.0475. Improvements on the unseen spacing and swap rules were smaller. Clean macro F1 decreased by 0.0021 and 0.0055, respectively. Clean false-positive rates rose from 2.78% to 3.00% for DistilBERT and from 2.27% to 2.67% for ModernBERT. These are single-seed comparisons; they do not establish variability or statistical significance.

| Clean test model | Game | Macro F1 | Toxic precision | Toxic recall | False-positive rate | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DistilBERT clean | Dota 2 | 0.8987 | 0.8730 | 0.8006 | 0.0281 | 0.0530 |
| DistilBERT clean | League | 0.8442 | 0.7255 | 0.7081 | 0.0272 | 0.0405 |
| DistilBERT augmented | Dota 2 | 0.8949 | 0.8613 | 0.7996 | 0.0311 | 0.0541 |
| DistilBERT augmented | League | 0.8498 | 0.7273 | 0.7273 | 0.0277 | 0.0425 |
| ModernBERT clean | Dota 2 | 0.8908 | 0.8835 | 0.7672 | 0.0245 | 0.0549 |
| ModernBERT clean | League | 0.8667 | 0.7947 | 0.7225 | 0.0190 | 0.0375 |
| ModernBERT augmented | Dota 2 | 0.8875 | 0.8695 | 0.7691 | 0.0279 | 0.0568 |
| ModernBERT augmented | League | 0.8519 | 0.7487 | 0.7129 | 0.0243 | 0.0413 |

League toxic recall remained lower than Dota 2 recall for every model. Alterations changed 82.1% of test messages for lookalikes, 85.2% for punctuation and spacing, and 85.0% for swaps; full results also isolate changed rows. Clean test Brier scores overall were 0.0493 and 0.0506 for clean and augmented DistilBERT, and 0.0498 and 0.0522 for clean and augmented ModernBERT. See `results/test_calibration.png` for reliability curves.

A review of clean augmented DistilBERT errors illustrates the ambiguity: the League message “do you know how fucking annoying it is” was labeled non-toxic but received 0.949, while “he is the one destroying our teamwork” was labeled toxic but received 0.012. Labels depend on dataset annotation policies, and a model score is not a definitive judgment.

Runs used one NVIDIA L40. Clean test inference over 7,650 messages took about 2.0–2.2 seconds for DistilBERT and 4.8 seconds for ModernBERT in this setup, with batch size 16; this timing includes the prediction loop and excludes tokenization. Training used BF16 while evaluation used the default prediction precision, which can cause small differences between checkpoint-selection metrics and reloaded-model scores. Timing is a single measurement and should not be treated as a general benchmark.

## Limitations

The evaluation uses one seed, two datasets with different labeling policies, and synthetic single-word changes. Some messages have no eligible word and remain unchanged. Scores on altered text should not be interpreted as measured performance on naturally occurring evasions. Training examples retain their original labels even when a spelling change affects readability. The chat demo is available through `uv run model.py demo --text "..."`; it reports uncertain scores for the original and a lookalike-altered version.

## Follow-up: comparing the base models

The clean ModernBERT minus DistilBERT test macro F1 difference is -0.0022. A paired bootstrap resampling matches separately within each game (2,000 replicates, seed 42) gives an exploratory 95% interval of -0.0090 to +0.0047; it describes test-sample uncertainty for these two trained checkpoints, not variation between training seeds. Clean test ROC AUC is 0.9561 for ModernBERT and 0.9603 for DistilBERT. Choosing thresholds on the same validation split used for checkpoint selection is exploratory; it does not materially change this comparison on test.

Match grouping prevents match overlap but does not prevent identical messages across matches: 2,172 of 7,650 test messages (28.4%) exactly match a training message from the same game. On the other 5,478 messages, clean test macro F1 is 0.8761 for DistilBERT and 0.8725 for ModernBERT. These post-hoc subsets are descriptive, not independently designed evaluation sets.

Both architectures used the handoff's DistilBERT recipe. That controlled ablation does not establish that the settings are optimal for ModernBERT. Both selected epoch 2, the last epoch tried. The per-epoch training logs were not retained when the TIDE pod was removed, so the shape of the learning curves cannot be assessed from these artifacts.

## ModernBERT tuning follow-up

We ran a validation-only sweep of clean ModernBERT models with seeds 42, 43, and 44. Each run trained for four epochs and selected its best epoch by overall clean validation macro F1 at the fixed 0.5 threshold. All runs used the same model revision, training data, batch size 16, AdamW, and 128-token limit as before. A four-epoch run has a different learning-rate schedule from the original two-epoch run, even when the peak rate and warmup match.

| Peak learning rate | Warmup | Seed 42 | Seed 43 | Seed 44 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1e-5 | 10% | 0.8893 | 0.8863 | 0.8874 | 0.8877 |
| 2e-5 | 0% | 0.8888 | 0.8885 | 0.8880 | 0.8884 |
| 2e-5 | 10% | 0.8917 | 0.8939 | 0.8909 | 0.8921 |
| 4e-5 | 10% | 0.8938 | 0.8902 | 0.8916 | 0.8919 |

We selected `2e-5` with 10% warmup by the mean across seeds; its margin over `4e-5` is only 0.0003. The mean of each seed's best epoch uses validation both for epoch selection and recipe selection, so these scores are optimistic and do not estimate generalization on their own. Nine of the twelve runs selected epoch 2; two selected epoch 3 and one selected epoch 1. Validation loss increased substantially by epochs 3–4, despite continued training, suggesting overfitting. This sweep does not establish the best possible ModernBERT configuration or compare both architectures across multiple training seeds.

Individual configurations, per-epoch training and validation histories, and validation metrics are in `results/tuning/`; `sweep_summary.csv` records the selected epochs and scores. The original test set had already been inspected and cannot provide a fresh confirmatory comparison.

### Exploratory test of the selected recipe

After fixing the recipe by validation, we evaluated all three selected checkpoints on the same test messages and fixed alterations used above. The test set had already been inspected during the earlier comparison, so these results are exploratory. The tuned models were trained on clean messages; this is not a retuning of the spelling-augmented model.

| Clean-trained model | Clean | Lookalike | Punctuation | Spacing | Swap |
| --- | ---: | ---: | ---: | ---: | ---: |
| DistilBERT, original seed 42 | 0.8901 | 0.8443 | 0.8138 | 0.8333 | 0.8338 |
| ModernBERT, original seed 42 | 0.8879 | 0.8437 | 0.8141 | 0.8436 | 0.8398 |
| Tuned ModernBERT, seed 42 | 0.8875 | 0.8448 | 0.8195 | 0.8468 | 0.8437 |
| Tuned ModernBERT, seed 43 | 0.8876 | 0.8470 | 0.8085 | 0.8443 | 0.8344 |
| Tuned ModernBERT, seed 44 | 0.8826 | 0.8442 | 0.8029 | 0.8423 | 0.8349 |
| Tuned ModernBERT, three-seed mean | 0.8859 | 0.8453 | 0.8103 | 0.8444 | 0.8377 |

The validation improvement did not translate into a higher clean test score than the original ModernBERT run or the single DistilBERT run. Averaged over the tuned seeds, clean Dota 2 macro F1 was 0.8905 and League macro F1 was 0.8581; corresponding toxic recalls were 0.7729 and 0.7321, and false-positive rates were 2.65% and 2.45%. The DistilBERT comparison uses only one training seed, so it cannot establish differences in training variability.

The 38,250 message-condition inputs for each tuned seed were checked against the original DistilBERT predictions and matched exactly in text, label, and changed status. Per-game and changed-only metrics, inference times, Brier scores, calibration plots, predictions, and errors are in `results/tuning/evaluation/`. The three selected model files were checksum-verified before inference.
