# CLAUDE.md — SpoofSentinel

Operating instructions for Claude Code. Read this file fully before any action. Then read, in order:
`docs/PROJECT_SPEC.md` → `docs/DATA.md` → `docs/ARCHITECTURE.md` → `docs/EXPERIMENTS.md` → `docs/DECISIONS.md` → `docs/ROADMAP.md`.

## 1. What this project is

**SpoofSentinel: Generalizable Audio Deepfake Detection Against Unseen Synthesis Attacks.**
CS455 Deep Learning course project (Fall 2026, Air University Multan). Binary classifier: `bonafide` (real human speech) vs `spoof` (TTS / voice conversion). Trained on ASVspoof 2019 LA, evaluated on (a) seen attacks, (b) unseen attacks, (c) real-world In-the-Wild data. Deployed as a FastAPI REST service.

Research question: *Which input representation, architecture, and augmentation choices reduce the generalization gap between seen-attack and unseen-attack / in-the-wild EER?*

Deadlines (hard):
- **Phase 1 — 2026-12-07**: proposal PDF with literature review, dataset description, EDA, preprocessing, splits, augmentation.
- **Phase 2 — 2026-12-21**: models, experiments, evaluation, deployed API, report, source code.

## 2. Hardware constraints (design for these)

- GPU: **NVIDIA GTX 1070, 8 GB VRAM** (Pascal, compute capability sm_61). No tensor cores — mixed precision (AMP) gives little to no speedup; default to FP32.
- CPU: Intel Xeon E3-1270 v3 (4 cores / 8 threads) → `num_workers` ≤ 6.
- RAM: 32 GB. Disk: 512 GB SSD + 1 TB HDD. Raw datasets on HDD, caches/checkpoints on SSD.
- **VERIFY FIRST**: recent PyTorch CUDA builds may have dropped Pascal support. Before anything else run:
  `python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"`
  If `sm_61` is absent or CUDA is unavailable, install a PyTorch wheel built for an older CUDA (e.g. cu126/cu118) that lists `sm_61`. Do not proceed with training until this passes.

## 3. Non-negotiable rules

1. **Never modify raw data.** `dataset/` (downloaded zips + their unzipped contents) is read-only. All derived artifacts go to `data/processed/` or `cache/`.
2. **Never hardcode dataset statistics** (class counts, durations, attack lists). Compute them from protocol/metadata files and write them to `reports/eda/`.
3. **Every run is reproducible**: fixed seeds (`torch`, `numpy`, `random`), full resolved config + git commit hash + `pip freeze` saved next to each checkpoint in `runs/<run_id>/`. Exact package versions are pinned in `requirements.lock.txt`.
4. **Config-driven**: no magic numbers in code. Everything tunable lives in `configs/*.yaml`, merged over `configs/base.yaml`.
5. **Model selection uses the dev set only.** The eval set (unseen attacks) and In-the-Wild are **test-only** — never used for early stopping, threshold tuning, or hyperparameter choice. Violating this invalidates the project.
6. **Decision threshold** for accuracy/precision/recall/F1/confusion matrix is the EER threshold computed on **dev**, then frozen and applied to eval and In-the-Wild.
7. **Pretrained models are one comparison row, not the project.** From-scratch models (E01–E14) are the core. The course explicitly penalises "using a pretrained model without meaningful experimentation".
8. Keep it minimal: no new dependency without a reason recorded in `docs/DECISIONS.md`. Prefer `soundfile` for I/O, `torch`/`torchaudio` for transforms.
9. Do not claim results you did not compute. Every number in the report must come from a file in `runs/` or `reports/`.
10. When something in these docs is marked **VERIFY**, verify it against the actual files/papers before relying on it, and record the outcome in `docs/DECISIONS.md`.

## 4. Repository layout (create exactly this)

`spoofsentinel/` below **is the repository root** (this folder) — do not create a nested `spoofsentinel/` directory. The only nested package is `src/spoofsentinel/`.

```
spoofsentinel/                  # = repo root
├── CLAUDE.md
├── README.md
├── requirements.txt            # readable dependency list
├── requirements.lock.txt       # pip freeze, exact versions (committed)
├── pyproject.toml              # package metadata; `pip install -e .` makes `spoofsentinel` importable
├── .gitignore
├── configs/
│   ├── base.yaml
│   └── experiments/            # one yaml per experiment ID (E01.yaml ...)
├── data/
│   └── processed/              # manifests (csv), stats (gitignored except manifests)
├── dataset/                    # raw downloads + unzipped LA/ and release_in_the_wild/ (gitignored, read-only)
├── cache/                      # wave/ int16 waveform memmaps, ssl/ pooled features (gitignored)
├── src/spoofsentinel/
│   ├── __init__.py
│   ├── config.py               # yaml load + deep merge → Cfg (dict with attribute access)
│   ├── seed.py
│   ├── data/
│   │   ├── manifests.py        # protocol/meta parsing → unified CSV manifests
│   │   ├── audio.py            # decode/mono/resample, trim, crop/pad, sliding windows (shared with API)
│   │   ├── wave_cache.py       # int16 memmap waveform cache reader/writer
│   │   ├── dataset.py          # torch Dataset: load, crop/pad, waveform aug
│   │   ├── augment.py          # waveform augmentations
│   │   └── sampler.py          # class-balanced sampler
│   ├── features/
│   │   └── frontends.py        # GPU feature extractors: logspec, mel, lfcc, raw (+ CMVN, SpecAugment)
│   ├── models/
│   │   ├── registry.py
│   │   ├── simple_cnn.py
│   │   ├── lcnn.py
│   │   ├── resnet.py
│   │   ├── rawnet_lite.py
│   │   └── ssl_head.py
│   ├── train.py                # training/validation loop, checkpointing, early stop
│   ├── evaluate.py             # scoring + metrics on dev/eval/itw
│   ├── metrics.py              # EER, min t-DCF (optional), clf metrics
│   ├── ssl_extract.py          # offline WavLM pooled feature extraction
│   └── plots.py                # loss curves, DET/ROC, confusion matrix, per-attack bars
├── scripts/
│   ├── verify_env.py
│   ├── build_manifests.py
│   ├── cache_waveforms.py      # decode once → cache/wave/<split>.int16.bin (DATA.md §6.1)
│   ├── run_eda.py
│   ├── run_experiment.sh
│   ├── make_results_table.py
│   └── export_model.py         # copy chosen run → api/model/ + model_card.json
├── notebooks/
│   └── 01_eda.ipynb            # thin wrapper over run_eda outputs, for the proposal
├── api/
│   ├── main.py                 # FastAPI app
│   ├── inference.py            # model loading + sliding-window scoring
│   ├── static/index.html       # minimal upload demo page
│   └── Dockerfile
├── tests/
│   ├── conftest.py             # tiny synthetic ASVspoof/ITW dataset fixture
│   ├── test_config.py
│   ├── test_audio.py           # audio.py + augment.py
│   ├── test_wave_cache.py
│   ├── test_manifests.py
│   ├── test_dataset.py
│   ├── test_frontends.py
│   ├── test_models.py
│   ├── test_metrics.py
│   └── test_api.py
├── runs/                       # per-run outputs (gitignored except summary csv)
├── reports/
│   ├── eda/
│   ├── figures/
│   └── results/
└── docs/
```

## 5. Commands (keep these working)

```bash
python scripts/verify_env.py                         # GPU/arch/libs check
python scripts/build_manifests.py --cfg configs/base.yaml
python scripts/run_eda.py --cfg configs/base.yaml    # writes reports/eda/*
python scripts/cache_waveforms.py --cfg configs/base.yaml --splits train dev eval itw
python -m spoofsentinel.train --cfg configs/experiments/E01.yaml
python -m spoofsentinel.evaluate --run runs/<run_id> --splits dev eval itw
python -m spoofsentinel.evaluate --run runs/<E01_run_id> --override configs/experiments/E09b.yaml   # eval-only ablation
python scripts/make_results_table.py                 # reports/results/summary.csv + .md
python -m spoofsentinel.ssl_extract --cfg configs/experiments/E20.yaml
python scripts/export_model.py --run runs/<run_id>   # → api/model/
uvicorn api.main:app --host 0.0.0.0 --port 8000      # Docker uses PORT=7860
pytest -q
```

## 6. Coding conventions

- Python 3.11, type hints, `ruff` formatting defaults, small modules.
- Logging via `logging`, not print. Progress via `tqdm`.
- Tensors: waveforms `[B, T]` float32 in [-1, 1]; features `[B, 1, F, T]` for 2D models, `[B, T]` for raw models.
- Labels: `bonafide = 0`, `spoof = 1`. Score = P(spoof) — higher means more likely fake. Keep this convention everywhere including the API.
- Write a test with every new module (shapes, determinism, metric correctness on toy data).

## 7. Order of work

Follow `docs/ROADMAP.md`. Phase 1 artifacts first (environment, manifests, EDA, preprocessing, augmentation demo figures) — they are due 2026-12-07.
