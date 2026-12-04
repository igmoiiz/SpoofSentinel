# Roadmap (today: 2026-12-03)

## Phase 1 — due 2026-12-07 (proposal PDF)

### Day 1 (Dec 3–4): environment and data
- [x] Recreate `.venv` with **Python 3.11** (the current one is 3.14); install torch from the cu126 index; confirm `sm_61` in the arch list; `pip freeze > requirements.lock.txt`; log the outcome in DECISIONS.md.
- [x] Create the repo skeleton exactly as in CLAUDE.md §4; first commit.
- [x] `scripts/verify_env.py`: Python, torch version, CUDA availability, `sm_61` in the arch list, soundfile/libsndfile version, free disk space on the data paths. Fail with a clear message.
- [x] Start the downloads in the background immediately: `LA.zip` (HDD), `release_in_the_wild.zip`. They are large and are the critical path.
- [x] `config.py` + `configs/base.yaml` loading and merging, with a test.

### Day 2 (Dec 4–5): manifests and EDA
- [x] `data/manifests.py` + `scripts/build_manifests.py` with all validations from DATA.md §3, plus tests on a tiny fake protocol file.
- [x] `scripts/run_eda.py` → every output in DATA.md §4 (CSV + PNG, 150 dpi, consistent style).
- [x] `notebooks/01_eda.ipynb` that loads and displays the EDA outputs.

### Day 3 (Dec 5–6): preprocessing and augmentation
- [x] `data/dataset.py`: decode, resample, crop/pad, optional trim. Tests check output shape `[64000]` and that eval mode is deterministic.
- [x] `scripts/cache_waveforms.py` (DATA.md §6.1): start it for train/dev as soon as the manifests exist; eval/itw can build overnight. Test: cache == on-the-fly decode.
- [x] `features/frontends.py`: logspec, mel and lfcc, with shape tests.
- [x] `data/augment.py`: gain, noise, rawboost_lite, SpecAugment. Figure showing the waveform and spectrogram before and after each one.
- [x] Smoke run: E01 on 2 % of train for 1 epoch. This proves the pipeline end to end and gives the epoch-time estimate. **Not needed for the proposal** — if Day 3 slips, move it to Dec 8 and protect Day 4.

### Day 4 (Dec 6–7): proposal
The proposal content comes from `PROJECT_SPEC.md` + `DATA.md` + the EDA figures. Written by Claude Code at the group's request (D-26) in `reports/proposal/`; the group reviews it before submission.
- Title, members, introduction, literature review (≥ 3 papers, each with its limitation)
- Problem statement and gap, motivation, objectives
- Proposed approach and candidate architectures (M0–M4)
- Dataset: source, size, classes, distribution, EDA, preprocessing, imbalance handling, splits, augmentation
- Expected outcomes

## Phase 2 — due 2026-12-21

| Dates | Work |
|---|---|
| Dec 8–9 | `models/` (M0–M3), `train.py`, `evaluate.py`, `metrics.py` with an EER unit test. Run ★E01–E03. |
| Dec 10–11 | ★E05, E13, E14 (architectures); E06, E07a/b, E08a/b (regularisation); E09a (silence, retrained) + E09b (eval-only on E01). |
| Dec 12–13 | ★E10–E12 sweeps on the 50 % subset; E15; E16 Optuna (8 trials, 10 %) overnight if a slot is free. |
| Dec 14–15 | ★E17–E19 augmentation; `ssl_extract.py` + ★E20. |
| Dec 16 | FINAL config, 3 seeds; `make_results_table.py`; every figure in EXPERIMENTS.md "Analyses". |
| Dec 17–18 | `api/` + tests + Dockerfile; deploy to HF Spaces; record testing evidence (pytest output, curl examples, screenshots). |
| Dec 19–20 | Report: architecture description, results, comparisons, over/underfitting, strengths and limitations, deployment instructions. README. Slides and demo script. |
| Dec 21 | Buffer and submission. |

## Definition of done (Phase 2)
- `pytest -q` passes.
- `reports/results/summary.md` holds every run, generated from files.
- Every rubric checklist item in PROJECT_SPEC.md §7 is ticked with an artifact path.
- The API responds at a public or local URL; the README has exact run instructions.
- The repo builds from a fresh clone, given the dataset paths in the config.
