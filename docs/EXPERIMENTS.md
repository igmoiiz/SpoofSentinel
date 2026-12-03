# Experiment Plan

## Rules
- One YAML per experiment: `configs/experiments/EXX.yaml`. It overrides `base.yaml` only where it differs.
- Change **one factor at a time** relative to the parent experiment listed below.
- Every experiment is evaluated on dev, eval and itw. Selection uses **dev only**.
- Report this row set per run: params, epochs trained, train time, dev EER, eval EER, itw EER, GAP_eval, GAP_itw, eval accuracy, precision, recall and F1 (all at the dev threshold).
- If time runs short, run the **Core** set (★) first. The others are extensions.

## Stage A — Representation (fixed backbone: SimpleCNN with BN, dropout 0.3, no augmentation)
| ID | Front-end | Parent | Purpose |
|---|---|---|---|
| ★E01 | logspec | — | baseline |
| ★E02 | mel | E01 | mel vs linear frequency resolution |
| ★E03 | lfcc | E01 | cepstral features (ASVspoof classic) |
| E04 | cqt | E01 | Müller et al. 2022 reported CQT/log-spec > mel (optional `nnAudio` dependency) |

The best front-end from E01–E04, chosen by **dev EER**, becomes `F*`. Note: dev EER may not separate the front-ends well, because the dev attacks are seen ones. Report all three test splits anyway and discuss.

## Stage B — Architecture (front-end F*)
| ID | Model | Purpose |
|---|---|---|
| ★E05 | LCNN | standard countermeasure baseline |
| ★E13 | ResNet18-1ch | more capacity |
| ★E14 | RawNetLite (raw waveform, no F*) | learned front-end |

## Stage C — Regularisation and normalisation (SimpleCNN + F*, unless the Stage B winner is cheap enough)
| ID | Change | Purpose |
|---|---|---|
| ★E06 | BatchNorm off | BN ablation (brief item 4) |
| ★E07 | dropout 0.0 vs 0.5 (two runs: E07a, E07b) | dropout ablation |
| ★E08 | weight decay 0 vs 1e-3 (E08a, E08b) | weight-decay ablation |
| E09 | silence trimming ON (train and test) | shortcut-learning control: does the score drop? |

## Stage D — Optimisation (best model so far)
| ID | Change | Purpose |
|---|---|---|
| ★E10 | lr ∈ {1e-3, 3e-4, 1e-4, 3e-5} | learning-rate sweep |
| ★E11 | optimizer ∈ {Adam, AdamW, SGD(momentum 0.9, lr ×10)} | optimizer comparison |
| ★E12 | batch size ∈ {16, 32, 64} | batch-size effect |
| E12b | epochs 10 vs 30 (no early stopping) | iteration count; shows over/underfitting on the curves |
| E15 | imbalance: none / class weights / balanced sampler | loss weighting |
| E16 | Optuna, 15–20 trials on (lr, wd, dropout, batch), each trial on 30 % of train for 8 epochs, objective dev EER | hyperparameter tuning |

## Stage E — Augmentation (best config)
| ID | Augmentation | Purpose |
|---|---|---|
| ★E17 | none → noise + gain | basic robustness |
| ★E18 | + RawBoost-lite | signal-level distortion |
| ★E19 | + SpecAugment | time/frequency masking |
| E19b | + codec (MP3/OGG cached) | compression robustness |

Expected pattern to test: augmentation mostly reduces **GAP_itw**, and reduces GAP_eval less. Report whatever actually happens.

## Stage F — Pretrained comparison (single row)
| ID | Model | Purpose |
|---|---|---|
| ★E20 | WavLM-base frozen + attentive layer-weighted head | upper reference; shows what pretrained speech representations give |
| E21 | wav2vec2-base, same head | encoder comparison (optional) |

## Final model
- `FINAL` = best configuration by dev EER among the from-scratch models, retrained with seeds 42, 1 and 7. Report mean ± std.
- The deployed API serves FINAL. Its seed is chosen by dev EER.
- Report E20 next to it in the table, so it is visible as a separate comparison row.

## Compute budget (estimates — **VERIFY** with a timing run on E01 for one epoch)
- ASVspoof 2019 LA train ≈ 25k utterances × 4 s.
- SimpleCNN on a GTX 1070: aim for an epoch of a few minutes. If an epoch exceeds 15 min, use `train_subset_frac: 0.5` for the sweeps (E10–E12, E15–E16) and full data for the final runs only.
- Evaluation on eval (~70k utterances) and itw (~32k) costs more than a training epoch. Run it once per finished run, not per epoch.
- Rough total: about 25–30 runs. Plan two runs per night.

## Analyses for the report
1. **Representation**: EER bar chart of the four front-ends across dev, eval and itw.
2. **Generalization gap**: scatter of dev EER (x) vs eval/itw EER (y), one point per run, with the diagonal = no gap.
3. **Per-attack**: heatmap of runs × attacks (A07–A19).
4. **Over/underfitting**: train vs dev loss curves for E07a/E07b and E12b. Identify where the curves diverge.
5. **Shortcut**: E09 vs its parent. If eval EER changes a lot, the model was using silence.
6. **Failure examples**: the 5 most confident wrong ITW predictions per class, with spectrograms.
7. **Limitations**:
   - English-only data
   - 2019-era synthesis systems
   - 4 s crop
   - no codec channel in the base training data
   - compute budget
   - single seed for the sweeps
