# Project Specification — SpoofSentinel

## 1. Title
**SpoofSentinel: Generalizable Audio Deepfake Detection Against Unseen Synthesis Attacks**

Group members: Abdul Moaiz (233507), Abdullah Nadeem (233577), Shah Abdullah (233585) · Section CS-A-F23-7th · Instructor: Dr. Abdul Jabbar

## 2. Problem
Text-to-speech (TTS) and voice-conversion (VC) systems now produce speech that humans frequently cannot distinguish from real speech. This enables voice-clone fraud, impersonation and attacks on voice-biometric authentication. Automatic spoofing countermeasures (CMs) exist, but they are trained on a fixed set of synthesis algorithms and are deployed against algorithms they have never seen.

## 3. Literature anchors (minimum set for the proposal — expand to 5–6)
| # | Reference | What it established | Limitation used as our gap |
|---|---|---|---|
| 1 | Wang et al., "ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech", *Computer Speech & Language* 64, 2020 | Standard LA dataset: 19 attacks (A01–A19); train/dev contain A01–A06, eval contains mostly unseen attacks | Defines the seen/unseen protocol we exploit |
| 2 | Liu et al., "ASVspoof 2021: Towards Spoofed and Deepfake Speech Detection in the Wild", arXiv:2210.02437 | CMs are fairly robust to codec/channel effects but generalize poorly across source datasets in the DF task | Cross-source generalization is unsolved |
| 3 | Müller et al., "Does Audio Deepfake Detection Generalize?", Interspeech 2022, arXiv:2203.16263 | Re-implemented 12 architectures; log/CQT spectrograms beat mel; models degrade heavily on real-world In-the-Wild data | Real-world gap; motivates feature comparison |
| 4 | Müller et al., "Harder or Different? Understanding Generalization of Audio Deepfake Detection", arXiv:2406.03512 | On ASVspoof 2021 DF and In-the-Wild, degradation is almost entirely due to *difference*, not *hardness*; more capacity may not help | Motivates augmentation/representation study rather than bigger models |
| 5 | Chen et al. (UR-AIR), "Channel-Robust Synthetic Speech Detection System for ASVspoof 2021", arXiv:2107.12018 | Large train→eval gap; channel/codec augmentation helps | Augmentation as a generalization lever |
| 6 | Huang et al., "Generalizable Audio Deepfake Detection via Latent Space Refinement and Augmentation", arXiv:2501.14240 | SSL features + latent augmentation evaluated on 2019 LA, 2021 LA/DF, ITW | Current SOTA direction; SSL comparison row |
| 7 | Müller et al., "Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?", arXiv:2106.12914, 2021 (verified D-26) | Reported that leading/trailing silence duration correlates with labels in ASVspoof 2019, enabling shortcut learning | Motivates the silence-trimming control experiment (E09) |

## 4. Problem statement (gap)
Countermeasures trained on ASVspoof 2019 LA achieve low error on attacks seen in training, but error rises sharply on unseen synthesis attacks and on real-world recordings. Prior work attributes this mostly to distribution *difference* rather than task *hardness* (Ref. 4), which implies that representation and augmentation choices — not model size — are the main levers. There is no single controlled study, under a fixed small compute budget, that isolates the effect of (i) input representation, (ii) architecture family, (iii) augmentation, and (iv) the dataset's silence shortcut on the **generalization gap**.

## 5. Objectives
1. Build a reproducible pipeline for ASVspoof 2019 LA + In-the-Wild (manifests, EDA, preprocessing, augmentation).
2. Train from-scratch CNN, LCNN, ResNet and raw-waveform models, plus one frozen-SSL comparison model.
3. Quantify the generalization gap: `GAP_eval = EER_eval − EER_dev` and `GAP_itw = EER_itw − EER_dev`.
4. Identify which representation/augmentation choices most reduce the gap.
5. Deploy the best model as a FastAPI REST service with sliding-window inference.

## 6. Expected outcomes
- Results table across ≥ 20 configurations with EER on dev / eval / ITW.
- Evidence (or refutation) that silence trimming changes performance → shortcut-learning analysis.
- Deployed API + demo page + Docker image + test evidence.
- Honest limitations: English-only data, attack coverage up to 2019 synthesis systems, small compute budget.

## 7. Rubric mapping (course brief → where it is satisfied)
| Rubric item | Weight | Artifact |
|---|---|---|
| Problem identification & proposal | 10% | §2–§6 of this file → proposal PDF |
| Literature review & dataset preparation | 15% | §3; `docs/DATA.md`; `reports/eda/`; `notebooks/01_eda.ipynb` |
| Model design & implementation | 20% | `docs/ARCHITECTURE.md`; `src/spoofsentinel/models/`, `train.py` |
| Experimentation & performance evaluation | 20% | `docs/EXPERIMENTS.md`; `reports/results/`; `reports/figures/` |
| Application development, testing & deployment | 20% | `api/`, `tests/`, Dockerfile, deployed URL |
| Presentation & demo | 10% | Live demo via `api/static/index.html` |
| Report & code quality | 5% | README, tests, configs, reproducibility |

### Phase 2 checklist from the brief (every item must have an artifact)
- [x] Loss function + optimizer defined (weighted CE; Adam/AdamW/SGD): `configs/base.yaml` (`loss`, `optim`); `train.py` `build_optimizer`; report §3.3
- [x] Training + validation loops: `src/spoofsentinel/train.py` (`train_epoch`, `score`); `tests/test_train.py`
- [x] Checkpoints + configs saved: `runs/<run_id>/` (`best.pt`, `last.pt`, `config.resolved.yaml`, `git_hash.txt`, `pip_freeze.txt`); D-31, D-33
- [x] Learning rate / optimizer / batch size / epochs experiments: E10_lr*, E11_sgd, E12_bs16/64 (Stage D, D-34); early stopping on epochs; report §4.4
- [x] Alternative architectures: E01, E05, E13, E14 (Stage B, D-29); report §4.2
- [x] Dropout + weight decay: E07a/b, E08a/b (Stage C, D-30); report §4.3
- [x] BatchNorm on/off: E06 vs E01 (D-30); report §4.3
- [x] Data augmentation on/off: E13 vs E17-E19 (Stage E, D-35); report §4.5
- [x] Hyperparameter tuning: Stage D sweeps (D-34) and E15 sampler vs class weights; E16 Optuna not run (optional, D-13)
- [x] Train/val loss curves: `reports/figures/loss_curves.png` (E07a/E07b); every `runs/<run_id>/log.csv`
- [x] Accuracy, precision, recall, F1 (+ EER, min t-DCF): `runs/<run_id>/metrics.json`; `reports/results/summary.csv`; min t-DCF not computed (optional)
- [x] Confusion matrix: `reports/figures/confusion_*.png`; report §4.7
- [x] Comparison table of configurations: `reports/results/summary.md`; report Appendix A
- [x] Over/underfitting analysis: `reports/figures/loss_curves.png`; report §4.3
- [x] Strengths and limitations discussion: report §6.2-6.3
- [x] Deployed REST API + testing evidence + deployment instructions: `api/`, `tests/test_api.py`, `api/Dockerfile`, `render.yaml`; `reports/figures/api_demo.png`, `api_curl_example.txt`, `pytest_summary.txt`; README; report §5
