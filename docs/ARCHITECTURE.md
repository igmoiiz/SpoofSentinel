# Architecture — System, Models, Training, Evaluation, Deployment

## 1. System overview

```
           ┌──────────────── offline ─────────────────┐            ┌──────── online ────────┐
 raw audio │ manifests → Dataset (decode, resample,   │            │ FastAPI /predict       │
 (FLAC/WAV)│ crop/pad, wave-aug) → DataLoader         │            │  upload → decode →     │
     ─────►│        │                                 │  best.pt   │  resample → windows →  │
           │        ▼                                 │ ─────────► │  model(frontend+net) → │
           │ Model = Frontend (GPU) → Backbone → Head │ +config    │  mean P(spoof) → JSON  │
           │        │                                 │ +threshold │                        │
           │        ▼                                 │            └────────────────────────┘
           │ train.py (loss, optim, sched, early stop)│
           │ evaluate.py (scores → EER/metrics/plots) │
           └──────────────────────────────────────────┘
```

The front-end is part of the model's `nn.Module`. A checkpoint therefore carries its own feature extraction, and the API cannot drift from training preprocessing.

## 2. Model interface

```python
class SpoofModel(nn.Module):
    def __init__(self, frontend: nn.Module, backbone: nn.Module, head: nn.Module): ...
    def forward(self, wav: Tensor) -> Tensor:   # wav [B, T] → logits [B, 2]
```
`models/registry.py` maps `model.name` → constructor. Every model is built from config only.

## 3. Models

All from-scratch models take ~4 s audio and output 2 logits. Parameter counts are targets; print the actual counts with `torchinfo` and record them in the results table.

### M0 — SimpleCNN (baseline, from scratch)
- 4 conv blocks: `Conv2d(3×3) → [BatchNorm] → ReLU → MaxPool(2)`, channels 16-32-64-128
- `AdaptiveAvgPool2d(1)` → `Dropout(p)` → `Linear(128, 2)`
- BatchNorm and dropout are config flags (used by the E06/E07 ablations).
- Target: < 0.5 M params.
- Why: the minimal "spectrogram = image" model. It anchors every comparison.

### M1 — LCNN (from scratch)
- Light CNN with Max-Feature-Map (MFM) activations: each MFM layer splits channels in half and takes the element-wise max.
- Layout (ASVspoof-baseline style): conv5×5 MFM → maxpool → [conv1×1 MFM, BN, conv3×3 MFM] ×4 with maxpools → global pooling → FC-MFM → dropout → FC(2)
- Target: ~0.5–1 M params; the implemented layout with global pooling has 164 k (D-27).
- Why: LCNN is the standard ASVspoof countermeasure baseline and is evaluated in Müller et al. 2022. MFM acts as competitive feature selection.

### M2 — ResNet18-1ch (from scratch)
- torchvision `resnet18(weights=None)`, with `conv1` set to 1 input channel and `fc` to 2 outputs.
- Optional: remove the initial maxpool for small inputs.
- Target: ~11 M params.
- Why: tests whether more depth and capacity help generalization. Müller et al. 2024 predicts it will not help much.

### M3 — RawNetLite (raw waveform, from scratch)
- Front: SincConv (learnable band-pass filters, 20 filters, kernel 1024, as in RawNet2; D-27), then abs → maxpool(3) → BN → LeakyReLU
- 6 residual 1D blocks with FMS (filter-wise feature map scaling, sigmoid gating)
- GRU(1024) → FC(2), or global average + FC if the GRU is slow on Pascal
- Target: < 1.5 M params (excluding the GRU option).
- Why: removes the hand-crafted spectrogram. It tests whether learned filters generalize better.
- Block details checked against RawNet2 (Tak et al., ICASSP 2021): D-27.

### M4 — SSL-Head (comparison row only)
- Offline: `microsoft/wavlm-base` (HuggingFace `transformers`), frozen, in eval mode, fp32.
  - For each utterance (same 4 s crop as the other models), take the hidden states of all layers (13 × [T', 768]).
  - Store mean and std pooling per layer → `[13, 1536]` in fp16, cached at `cache/ssl/<model>/<split>.npy` (D-36).
  - Size ≈ 40 KB per utterance. **VERIFY** the total after extraction.
- Trainable head:
  - Learnable softmax weights over the 13 layers
  - `LayerNorm → Linear(1536, 256) → ReLU → Dropout → Linear(256, 2)`
- Limitation: waveform augmentation is impossible with cached features. Document this.
- **VERIFY** that WavLM-base downloads and runs on the GTX 1070 within memory. If it does not, fall back to `facebook/wav2vec2-base`.

## 4. Training (`train.py`)

| item | default | notes |
|---|---|---|
| loss | CrossEntropy with `class_weights: auto` | E15 compares weighting strategies |
| optimizer | Adam, lr 1e-4, betas (0.9, 0.999) | E10–E12 vary these |
| weight decay | 1e-4 (AdamW when > 0) | E08 varies this |
| scheduler | cosine annealing with linear warmup (1 epoch) | |
| batch size | 32 (RawNetLite 24) | LCNN at 64 spills past 8 GB (D-27) |
| epochs | max 30 | |
| early stopping | patience 6 on **dev EER** | |
| grad clip | 5.0 | |
| precision | FP32 | Pascal has no tensor cores |
| `num_workers` | 6, `pin_memory=True`, `persistent_workers=True` | |
| seed | 42; final configs rerun with seeds 42 / 1 / 7 when time allows | report mean ± std |

Per epoch, logged to `runs/<run_id>/log.csv` and TensorBoard:
- train loss, train accuracy
- dev loss, dev EER, dev accuracy
- learning rate, wall time of the training pass and of dev scoring (`train_s`, `dev_s`)
- TensorBoard is not used: `log.csv` plus `plots.py` cover the curves without another dependency

Saved to `runs/<run_id>/`:
- `best.pt` (lowest dev EER) and `last.pt`
- `config.resolved.yaml`
- `git_hash.txt` (plus a `-dirty` flag if the working tree had uncommitted changes)
- `pip_freeze.txt` (exact package versions of the environment that produced the run)
- `dev_threshold.json`
- `params.json` (parameter count, model size in MB)

Run id format: `{exp_id}_{model}_{frontend}_{YYYYmmdd-HHMM}`.

## 5. Evaluation (`evaluate.py`, `metrics.py`)

For each split ∈ {dev, eval, itw}, write `scores_<split>.csv` with columns `utt_id, label, attack, score`, where score = P(spoof).

Metrics, all computed from the score files:
- **EER** (primary)
  - Computed from the ROC curve.
  - Implemented in numpy.
  - Unit-tested on toy data with a known answer.
- **min t-DCF** (secondary; ASVspoof 2019 only)
  - Requires the official ASV scores and the official t-DCF parameters.
  - **VERIFY** that ASV score files exist inside LA.zip. If they are absent, omit min t-DCF and state why.
- **Threshold-based metrics**: accuracy, precision, recall and F1 for the spoof class, plus balanced accuracy and the confusion matrix.
  - All use the **dev EER threshold**, frozen.
- **Per-attack EER** on eval: each attack's spoofs vs all bonafide.
- **Generalization gaps**: `GAP_eval = EER_eval − EER_dev` and `GAP_itw = EER_itw − EER_dev`.
- **Plots** (`plots.py` → `reports/figures/`):
  - loss and EER curves
  - DET or ROC curves per split
  - confusion matrices
  - per-attack EER bars
  - score histograms per class
  - Grad-CAM on a spectrogram model (optional, for the discussion)

`scripts/make_results_table.py` aggregates every `runs/*/metrics.json` into `reports/results/summary.csv` and `.md`.

## 6. Deployment (`api/`)

- **Framework**: FastAPI + Uvicorn. CPU inference by default; the GPU is used if available.
- **Model packaging**:
  - `api/model/` contains `best.pt`, `config.resolved.yaml`, `dev_threshold.json` and `metrics.json`, copied from the chosen run by `scripts/export_model.py --run runs/<run_id>` (it also writes `api/model/model_card.json` with run id, git hash and EERs for `/model-info`).
  - The model is loaded once at startup.

### Endpoints
| method | path | input | output |
|---|---|---|---|
| GET | `/health` | — | `{"status":"ok"}` |
| GET | `/model-info` | — | model name, front-end, experiment id, dev/eval/itw EER, threshold, version |
| POST | `/predict` | multipart `file` (wav/flac/ogg/mp3), optional `?threshold=` | `{"p_spoof": float, "label": "spoof" \| "bonafide", "threshold": float, "duration_s": float, "n_windows": int, "window_scores": [float], "latency_ms": float}` |
| GET | `/` | — | static `index.html`: file upload, result bar, window-score sparkline |

### Validation and safety
- Maximum upload 20 MB and maximum 60 s of audio; return HTTP 413 or 422 beyond these.
- Reject undecodable files with HTTP 415.
- Never write uploads to disk; decode from bytes in memory.
- No auth is needed for a course demo. Note this as a limitation.

### Inference
- Same preprocessing as eval: decode → mono → 16 kHz → int16 precision (as in the waveform cache, D-32) → windows of 4 s with hop 2 s, repeat-padding the last window.
- Run the batch through the model; the result is the mean of the window P(spoof) values.

### Containerisation and hosting
- **Port**: the app listens on the `PORT` environment variable, default **8000** (local `uvicorn` and tests). The Dockerfile sets `ENV PORT=7860` (the HuggingFace Spaces convention) and starts `uvicorn api.main:app --host 0.0.0.0 --port ${PORT}`. Locally: `docker run -p 8000:7860 ...`.
- `api/Dockerfile`: `python:3.11-slim`, CPU torch wheel, `libsndfile1`, non-root user, pinned versions from `requirements.lock.txt`.
- **Target**: a HuggingFace Space with the Docker SDK. Fallback: run locally with `docker run`.
- The brief accepts local deployment, but saving a model file alone does not count.

### Tests (`tests/test_api.py` with FastAPI `TestClient`)
- health check
- prediction on generated sine-wave audio (checks response shape and range only)
- unsupported file → 415
- oversize upload → 413
- multi-window audio → `n_windows > 1`

## 7. Optional client
A Flutter app with a mic-record → POST `/predict` → result screen. Build it only after all graded items are done. It is not in the rubric.
