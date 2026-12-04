# Data — Sources, Layout, EDA, Preprocessing, Splits, Augmentation

## 1. Datasets

| Key | Dataset | Role | Source | Licence (as listed) |
|---|---|---|---|---|
| `asv19` | ASVspoof 2019 Logical Access (LA) | train / dev / eval | https://datashare.ed.ac.uk/handle/10283/3336 — direct: https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip — mirror: https://zenodo.org/records/6906306 | ODC-By 1.0 |
| `itw` | In-the-Wild (Müller et al. 2022) | test only (real-world) | https://huggingface.co/datasets/mueller91/In-The-Wild — direct: https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip | Apache 2.0 (Fraunhofer page); HF card lists CC-BY-SA-4.0 — **VERIFY and cite both** |

Download **only `LA.zip`** for ASVspoof 2019 (the PA partition is not used). The Zenodo record totals 25.3 GB for LA+PA; exact LA size is **VERIFY** after download.

Optional, only if time remains: ASVspoof 2021 LA/DF eval (official links on asvspoof.org — **VERIFY**), MLAAD (multilingual).

## 2. On-disk layout

Raw data is downloaded into `dataset/` at the project root and unzipped in place:

```
dataset/                                  # project root, gitignored, read-only
├── LA/                                   # unzipped LA.zip (read-only)
│   ├── ASVspoof2019_LA_train/flac/*.flac
│   ├── ASVspoof2019_LA_dev/flac/*.flac
│   ├── ASVspoof2019_LA_eval/flac/*.flac
│   └── ASVspoof2019_LA_cm_protocols/
│       ├── ASVspoof2019.LA.cm.train.trn.txt
│       ├── ASVspoof2019.LA.cm.dev.trl.txt
│       └── ASVspoof2019.LA.cm.eval.trl.txt
└── release_in_the_wild/                  # unzipped ITW
    ├── *.wav
    └── meta.csv
```

Paths are set in `configs/base.yaml` (`paths.asv19_root`, `paths.itw_root`). **VERIFY** the exact folder and file names after unzipping and update the config, not the code.

### Protocol format (ASVspoof 2019 LA CM)
Whitespace-separated, 5 columns, no header:
```
SPEAKER_ID  UTTERANCE_ID  -  ATTACK_ID  KEY
LA_0079     LA_T_1138215  -  -          bonafide
LA_0079     LA_T_1271820  -  A01        spoof
```
- `ATTACK_ID` is `-` for bonafide, `A01`–`A19` for spoof.
- **VERIFY** column order on the real files before parsing; assert 5 columns per line.

### In-the-Wild metadata
`meta.csv` with columns expected to be `file, speaker, label`, where label ∈ {`bona-fide`, `spoof`}. **VERIFY** exact column names and label strings; normalise to `bonafide`/`spoof`.

## 3. Unified manifest (output of `scripts/build_manifests.py`)

One CSV per split in `data/processed/manifests/`: `train.csv`, `dev.csv`, `eval.csv`, `itw.csv`.

| column | type | notes |
|---|---|---|
| `utt_id` | str | unique within split |
| `path` | str | absolute path to audio |
| `label` | int | 0 = bonafide, 1 = spoof |
| `attack` | str | `bonafide`, `A01`…`A19`, or `itw_spoof` |
| `speaker` | str | |
| `split` | str | train / dev / eval / itw |
| `duration_s` | float | from `soundfile.info`, no full decode |
| `sample_rate` | int | |
| `seen_attack` | bool | True if attack ∈ train attack set (computed, not hardcoded) |

Validation in `build_manifests.py` (fail loudly):
- every path exists; no duplicate `utt_id`;
- no speaker overlap between train and eval — **report** overlap counts, do not fix (official splits are kept);
- sample rates collected; non-16 kHz files counted (ITW is expected to need resampling — **VERIFY**).

## 4. EDA plan (`scripts/run_eda.py` → `reports/eda/`)

All numbers computed from manifests; nothing hardcoded.

1. `counts.csv` — utterances per split × label; per split × attack. Bar chart.
2. Imbalance ratio spoof:bonafide per split.
3. Duration distribution per split × label (histogram + boxplot); min/median/max.
4. Sample-rate table per dataset.
5. Speakers per split; utterances per speaker.
6. **Silence analysis** — for a stratified random sample (e.g. 2,000 per split): leading and trailing silence duration via energy VAD (`top_db` from config). Plot distributions by label. This tests the known silence shortcut (Ref. 7 in PROJECT_SPEC).
7. Example visuals: waveform + log-spectrogram + mel + LFCC + CQT for one bonafide and one spoof per attack family.
8. Mean log-spectrogram per class and the difference map (bonafide − spoof).
9. Seen vs unseen attack table (which attacks appear in train/dev vs eval).

Notes for the report:
- **Missing values**: not applicable to raw audio; instead report corrupt/unreadable files (expected 0) and zero-length or all-silent files.
- **Noise**: ASVspoof 2019 LA is clean studio-quality speech; ITW contains background noise/music. That mismatch is part of the research question.

## 5. Splits

- **Train**: ASVspoof 2019 LA train (official).
- **Validation**: ASVspoof 2019 LA dev (official) — same attack set as train ⇒ "seen" condition. Used for early stopping, model selection, threshold.
- **Test 1 — Eval**: ASVspoof 2019 LA eval (official) — mostly unseen attacks.
- **Test 2 — ITW**: In-the-Wild, full set, test only.
- Official splits are kept so results are comparable with the literature. Justify this in the proposal.
- Optional fast-iteration subset: `train_subset_frac` in config (stratified by attack, fixed seed) for smoke tests and HP sweeps; final runs use 100 %.

## 6. Preprocessing (identical in training, evaluation and API)

1. Decode with `soundfile` → float32 mono. If stereo, average channels.
2. Resample to **16 kHz** if needed (`scipy.signal.resample_poly`, D-20).
3. Optional silence trim (`preprocess.trim_silence.train` / `.test`, energy-based, `top_db`), applied before crop/pad. Default **off** for both; E09a turns on both, E09b turns on `test` only (evaluation of an existing checkpoint).
4. Fixed length **L = 64,000 samples (4.0 s)**:
   - train: random crop if longer; **repeat-pad** if shorter;
   - dev/eval/itw: deterministic crop from start; repeat-pad if shorter.
   - API: sliding windows of L with 50 % overlap; score = mean of window P(spoof).
5. Peak-normalise is **off** by default (amplitude can be a cue; ablate only if time).
6. Feature front-end runs on GPU inside the model forward (`features/frontends.py`):

| front-end | settings (defaults in base.yaml) | output |
|---|---|---|
| `logspec` | STFT n_fft 512, win 400 (25 ms), hop 160 (10 ms), Hann; log(|X|² + 1e-6) | [B,1,257,401] |
| `mel` | as above + 80 mel bins, log | [B,1,80,401] |
| `lfcc` | torchaudio `LFCC`, 60 coeffs (20 static + Δ + ΔΔ), linear filterbank | [B,1,60,401] |
| `cqt` | via `nnAudio` CQT, 84 bins, hop 160 — **not implemented** (E04 dropped, D-13); listed for future work | [B,1,84,T] |
| `raw` | waveform passthrough | [B,64000] |

7. Normalisation: per-utterance mean/variance normalisation over time per frequency bin (instance CMVN). Rationale: no train-set statistics leak into test sets.

### 6.1 Waveform cache (`scripts/cache_waveforms.py`, `data.source: wave_cache`)

The CPU (4 cores) cannot decode FLAC fast enough to keep the GPU busy, and eval (~71k files) + itw (~32k) are re-scored for every run. So steps 1–2 above (decode → mono → 16 kHz) are run **once** per split and stored:

- `cache/wave/<split>.int16.bin` — all utterances concatenated, raw int16, opened with `np.memmap(mode="r")`.
- `cache/wave/<split>.index.csv` — `utt_id, offset, length` in manifest order.
- `cache/wave/<split>.meta.json` — manifest hash (provenance), sample rate, total samples, build time. The Dataset refuses a cache that lacks any requested `utt_id` or has a different sample rate; a subset of the split (`train_subset_frac`) is allowed.

Everything after step 2 (trim, crop/pad, augmentation, front-end) still runs on the fly, so E09a/E09b and random crops work unchanged. Full-length audio is stored (not 4 s crops), so the cache is valid for every experiment.

- int16 quantisation is lossless for the 16-bit FLAC sources; ITW WAVs are converted after resampling (**VERIFY** ITW bit depth; record the max abs error vs float decode in DECISIONS.md).
- Expected size is a few GB per split on the SSD; `cache_waveforms.py` logs the exact size (**VERIFY**).
- A test checks that a cached utterance equals the on-the-fly decode (`data.source: raw_audio`) to within int16 rounding. The API always decodes raw audio with the same steps 1–2, so training/API preprocessing stays identical.

## 7. Class imbalance

ASVspoof 2019 LA is strongly spoof-heavy (exact ratio computed in EDA). Options, selected by config:
- `loss.class_weights: auto` — inverse-frequency weights from the train manifest (default);
- `sampler: balanced` — `WeightedRandomSampler` producing ~50/50 batches;
- ablation E15 compares the balanced sampler against class weights (the default; reused from the Stage D subset baseline).

## 8. Augmentation (`data/augment.py`, train split only, config-switchable)

Waveform-level (CPU, in Dataset):
| name | description | params |
|---|---|---|
| `gain` | random gain | ±6 dB |
| `noise` | additive white/pink noise at random SNR | SNR 10–40 dB |
| `rawboost_lite` | simplified RawBoost: random FIR band filtering + impulsive noise + stationary coloured noise (re-implemented, not copied) | per-config |
| `codec` | MP3/OGG re-encode via ffmpeg at random bitrate — **not implemented** (E19b dropped for compute, D-13); future work | 32–128 kbps |
| `speed` | NOT used — changes synthesis artefacts' spectral position; document why |

Spectrogram-level (GPU, in model forward, train mode only):
| `specaugment` | 2 freq masks (F=20), 2 time masks (T=40) |

Each augmentation probability `p` is in config. Phase 1 proposal includes before/after figures for each.

## 9. Things that would invalidate results (guardrails)
- Using eval or ITW for any choice (threshold, epoch, HP).
- Different preprocessing between training and API.
- Computing normalisation statistics on test data.
- Reporting eval accuracy without the EER — accuracy is misleading under imbalance.
