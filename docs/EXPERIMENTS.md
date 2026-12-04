# Experiment Plan

## Rules
- One YAML per experiment: `configs/experiments/EXX.yaml`. It overrides `base.yaml` only where it differs.
- Change **one factor at a time** relative to the parent experiment listed below.
- Every experiment is evaluated on dev, eval and itw. Selection uses **dev only**.
- Report this row set per run: params, epochs trained, train time, train fraction, dev EER, eval EER, itw EER, GAP_eval, GAP_itw, eval accuracy, precision, recall and F1 (all at the dev threshold).
- If time runs short, run the **Core** set (★) first. The others are extensions.
- IDs are stable labels, not an execution order (E13/E14 belong to Stage B). Do not renumber; other docs and run ids refer to them.

### Selection and tie-break rule (pre-registered — fixed before any result exists)
1. Pick the lowest **dev EER**.
2. If two candidates are within **0.2 percentage points** dev EER of each other, prefer the lower **dev CE loss**.
3. If still tied, prefer the **cheaper** model/front-end (fewer parameters, then faster epoch).

Eval and ITW numbers are never consulted for any of these steps.

## Stage A — Representation (fixed backbone: SimpleCNN with BN, dropout 0.3, no augmentation)
| ID | Front-end | Parent | Purpose |
|---|---|---|---|
| ★E01 | logspec | — | baseline |
| ★E02 | mel | E01 | mel vs linear frequency resolution |
| ★E03 | lfcc | E01 | cepstral features (ASVspoof classic) |

The best front-end from E01–E03 under the selection rule becomes `F*`. Note: dev EER may not separate the front-ends well, because the dev attacks are seen ones; that is why the tie-break rule exists. Report all three test splits anyway and discuss.

## Stage B — Architecture (front-end F*)
| ID | Model | Purpose |
|---|---|---|
| ★E05 | LCNN | standard countermeasure baseline |
| ★E13 | ResNet18-1ch | more capacity |
| ★E14 | RawNetLite (raw waveform, no F*) | learned front-end |

## Stage C — Regularisation, normalisation, shortcut control (SimpleCNN + F*, unless the Stage B winner is cheap enough)
| ID | Change | Purpose |
|---|---|---|
| ★E06 | BatchNorm off | BN ablation (brief item 4) |
| ★E07a | dropout 0.0, **early stopping off, full 30 epochs** | dropout ablation + over/underfitting curves |
| ★E07b | dropout 0.5 | dropout ablation |
| ★E08a | weight decay 0 | weight-decay ablation |
| ★E08b | weight decay 1e-3 | weight-decay ablation |
| ★E09a | silence trimming ON in train **and** test | does a model trained without the silence cue generalize differently? |
| ★E09b | **no training**: re-evaluate the trained E01 checkpoint with silence trimming ON at test time only | cleanest shortcut test: if E01's EER jumps when silence is removed, it relied on silence |

E09b is evaluation-only (`python -m spoofsentinel.evaluate --run runs/<E01 run> --override configs/experiments/E09b.yaml`), so it costs minutes, not a training slot.

## Stage D — Optimisation (best model so far, on `train_subset_frac: 0.5`)
All Stage D runs train on a fixed, attack-stratified 50 % subset (seed 42). Each sweep includes its own subset baseline so comparisons are fair. Final runs use 100 %.

| ID | Change | New runs | Purpose |
|---|---|---|---|
| ★E10 | lr ∈ {1e-3, 3e-4, 1e-4, 3e-5} | 4 (1e-4 is the subset baseline) | learning-rate sweep |
| ★E11 | SGD (momentum 0.9, lr ×10) vs Adam/AdamW (= E10 baseline; `adam` + weight decay already is AdamW, D-30) | 1 | optimizer comparison |
| ★E12 | batch size ∈ {16, 64} vs 32 (= E10 baseline) | 2 | batch-size effect |
| E15 | balanced sampler vs class weights (= E10 baseline) | 1 | imbalance handling |
| E16 | Optuna, **8 trials** on (lr, wd, dropout, batch), each trial on **10 %** of train for 8 epochs, objective dev EER; run overnight | 1 slot | hyperparameter tuning (optional — if skipped, E10–E12 are the tuning evidence) |

## Stage E — Augmentation (best config, full data)
| ID | Augmentation | Purpose |
|---|---|---|
| ★E17 | none → noise + gain | basic robustness |
| ★E18 | + RawBoost-lite | signal-level distortion |
| ★E19 | + SpecAugment | time/frequency masking |

Expected pattern to test: augmentation mostly reduces **GAP_itw**, and reduces GAP_eval less. Report whatever actually happens.

## Stage F — Pretrained comparison (single row)
| ID | Model | Purpose |
|---|---|---|
| ★E20 | WavLM-base frozen + attentive layer-weighted head | upper reference; shows what pretrained speech representations give |

## Dropped for compute budget (D-13) — mention in the report as future work
| ID | What | Why dropped |
|---|---|---|
| E04 | CQT front-end | extra dependency (`nnAudio`); log-spec already covers the linear-resolution hypothesis |
| E12b | epochs 10 vs 30 | replaced by E07a (early stopping off, full curves) |
| E19b | codec augmentation | slow ffmpeg re-encode + cache |
| E21 | wav2vec2-base head | second pretrained row adds nothing to the from-scratch story |

## Final model
- `FINAL` = best configuration among the from-scratch models under the selection rule, retrained on 100 % with seeds 42, 1 and 7. Report mean ± std.
- The deployed API serves FINAL. Its seed is chosen by dev EER.
- Report E20 next to it in the table, so it is visible as a separate comparison row.

## Compute budget (estimates — **VERIFY** with a timing run on E01 for one epoch)
- ASVspoof 2019 LA train ≈ 25k utterances × 4 s; eval ≈ 71k; itw ≈ 32k.
- With 4 CPU cores, audio decoding is the expected bottleneck. Decode every split once into the int16 waveform cache (`data.wave_cache`, see DATA.md §6.1); training and evaluation then read from the SSD memmap.
- Evaluation on eval and itw runs once per finished run, not per epoch.

| Block | Runs | GPU slots (full-data run = 1, 50 % run = 0.5) |
|---|---|---|
| Stage A | 3 | 3 |
| Stage B | 3 | 3 |
| Stage C (E09b is eval-only) | 6 | 6 |
| Stage D (50 % subset) | 9 | 4.5 |
| E16 Optuna (optional) | 8 trials | 1 |
| Stage E | 3 | 3 |
| E20 (extraction + head) | 1 | 1 |
| FINAL extra seeds | 2 | 2 |
| **Total** | | **≈ 23.5** of ~28 available (2 per night, Dec 8–21) |

The ~4.5-slot margin absorbs reruns. If the E01 timing run shows an epoch > 15 min, also run Stage C on the 50 % subset.

## Analyses for the report
1. **Representation**: EER bar chart of the three front-ends across dev, eval and itw.
2. **Generalization gap**: scatter of dev EER (x) vs eval/itw EER (y), one point per run, with the diagonal = no gap.
3. **Per-attack**: heatmap of runs × attacks (A07–A19).
4. **Over/underfitting**: train vs dev loss curves for E07a (no early stopping, 30 epochs) and E07b. Identify where the curves diverge and where early stopping would have stopped.
5. **Shortcut**: E09b vs E01 (same weights, silence removed at test time) and E09a vs E01 (retrained without silence). Also report, from the EDA, what share of the deterministic 4 s eval crop is leading silence — the start-crop makes this cue more visible to the model.
6. **Failure examples**: the 5 most confident wrong ITW predictions per class, with spectrograms.
7. **Limitations**:
   - English-only data
   - 2019-era synthesis systems
   - 4 s crop
   - no codec channel in the base training data
   - compute budget (sweeps on a 50 % subset; dropped experiments listed above)
   - single seed for the sweeps
