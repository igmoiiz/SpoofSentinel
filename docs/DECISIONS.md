# Decision Log (ADR-lite)

Format: `D-NN | date | decision | why | alternatives rejected`. Claude Code appends new entries. Existing ones are not edited; to change one, add a superseding entry.

| ID | Date | Decision | Why | Rejected |
|---|---|---|---|---|
| D-01 | 2026-12-03 | Topic: audio deepfake detection with a generalization-gap focus | Real-world relevance; public labelled data with built-in seen/unseen splits; meets every brief item | Cotton disease, Roman Urdu sentiment, road damage, IDS (rejected by the group) |
| D-02 | 2026-12-03 | Train on ASVspoof 2019 LA; test on 2019 eval + In-the-Wild | Most established dataset; official splits allow comparison with the literature; ITW measures real-world transfer | ASVspoof 2021 as training data (eval-only by design); MLAAD (time) |
| D-03 | 2026-12-03 | Keep official splits; no re-splitting | Comparable to published results; eval already contains unseen attacks | Random re-split (would leak attacks and speakers) |
| D-04 | 2026-12-03 | PyTorch + torchaudio transforms; `soundfile` for I/O | Course allows PyTorch; torchaudio I/O backends have changed across recent versions (**VERIFY** the installed version's behaviour); soundfile is stable | TensorFlow; librosa in the training loop (CPU-bound) |
| D-05 | 2026-12-03 | Features computed on GPU inside the model | No multi-GB feature cache; preprocessing is identical in training and API | Precomputing spectrograms to disk |
| D-06 | 2026-12-03 | Fixed 4 s input, repeat padding, random crop in training | Standard in ASVspoof work; bounded VRAM; enables batching | Variable length with packing |
| D-07 | 2026-12-03 | Primary metric is EER; threshold metrics use the frozen dev EER threshold | Imbalanced data makes accuracy misleading; a frozen threshold avoids test leakage | Accuracy as primary; tuning the threshold on eval |
| D-08 | 2026-12-03 | Pretrained SSL only as a frozen, cached comparison row (E20) | Brief penalises "pretrained model without meaningful experimentation"; GTX 1070 cannot fine-tune WavLM comfortably | WavLM fine-tuning as the main model |
| D-09 | 2026-12-03 | FP32 training | Pascal GPU has no tensor cores; AMP adds complexity for little gain | AMP |
| D-10 | 2026-12-03 | FastAPI + Docker; HuggingFace Spaces as host | Matches the brief's suggested stack; free CPU hosting; Docker is reproducible | Streamlit only (weaker "REST API" evidence); Flask |
| D-11 | 2026-12-03 | Inverse-frequency class weights by default | Simple; no data duplication; sampler compared in E15 | Oversampling as the default |
| D-12 | 2026-12-03 | Silence-trimming control experiment (E09) | Literature reports a silence shortcut in ASVspoof 2019 (**VERIFY** the reference) | Ignoring it |
| D-13 | 2026-12-03 | Cut the run plan to ≈ 23.5 GPU slots: drop E04 (CQT), E12b, E19b (codec), E21 (wav2vec2); Stage D sweeps on a 50 % subset with their own subset baseline; E15 → 1 new run; E16 → 8 trials on 10 % (optional) | Original plan was ~37 runs + 15–20 Optuna trials for ~28 slots (2/night, Dec 8–21) | Keeping everything and hoping; dropping the eval/itw scoring per run |
| D-14 | 2026-12-03 | Decode audio once into an int16 memmap waveform cache (`cache/wave/`, DATA.md §6.1); trim/crop/aug/front-end stay on the fly | 4-core CPU cannot decode FLAC fast enough; eval+itw (~100k files) are re-scored every run. Full-length storage keeps the cache valid for all experiments | Caching 4 s crops (breaks random crop/trim); caching spectrograms (rejected in D-05) |
| D-15 | 2026-12-03 | `requirements.lock.txt` (pip freeze, committed) + `pip_freeze.txt` in every run dir; Python 3.11 venv | `requirements.txt` was unpinned, contradicting CLAUDE.md rule 3; the existing venv was Python 3.14 | Pinning by hand in requirements.txt; conda env file |
| D-16 | 2026-12-03 | Split E09 into E09a (trim train+test, retrained) and E09b (trim test only on the E01 checkpoint, eval-only); `preprocess.trim_silence` becomes `{train, test}` | Eval uses a deterministic start-crop, so leading silence fills part of every 4 s eval window; E09b isolates whether a trained model *uses* silence, at near-zero cost | Single E09 (confounds "retrained without cue" with "relies on cue") |
| D-17 | 2026-12-03 | Pre-registered selection/tie-break rule: lowest dev EER; within 0.2 pp → lower dev CE loss; then cheaper model (EXPERIMENTS.md) | Dev contains only seen attacks, so dev EERs may be nearly tied; fixing the rule before results prevents eval/itw from influencing the choice | Choosing by eyeballing all splits (test leakage) |
| D-18 | 2026-12-03 | API reads `PORT` (default 8000); Dockerfile sets `PORT=7860`; `scripts/export_model.py` added to the layout; E20 uses `data.source: ssl_cache`, `frontend: none` | Removes the 8000/7860 and E20 `frontend: raw` inconsistencies; export script was referenced but not in the layout | Hardcoding one port; leaving E20 implicit |
| D-19 | 2026-12-03 | Raw data lives in `dataset/` at the project root (gitignored, read-only), not `data/raw/` | Downloads go there directly (Free Download Manager); avoids a second 16 GB copy | Moving/symlinking into `data/raw/` |
| D-20 | 2026-12-03 | Resample with `scipy.signal.resample_poly` (CPU, in data/audio.py); config is a nested dict with attribute access (`Cfg`), not dataclasses; `pyproject.toml` for an editable install | One numpy-only preprocessing path shared by cache builder, Dataset, EDA and API, independent of torchaudio I/O/API churn (D-04); a dict keeps yaml overrides schema-free; `python -m spoofsentinel.*` needs the package importable | torchaudio resample; full dataclass schema; sys.path hacks |
| D-21 | 2026-12-04 | Dataset layout verified against the unzipped files; config paths unchanged | LA: `ASVspoof2019_LA_{train,dev,eval}/flac`, protocols `ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt` with columns SPEAKER UTT - ATTACK KEY; every protocol ID has a file (0 missing). dev/eval folders hold 142/696 extra files, all ASV enrollment utterances, which the manifests ignore. LA audio is 16 kHz mono PCM_16. ITW: `meta.csv` header `file,speaker,label`, labels `bona-fide`/`spoof`, 1:1 with the wav files on disk; audio is 16 kHz mono 32-bit float, so the int16 cache quantises by at most 1/65536 (acceptable). Eval A16/A19 reuse train's A04/A06 systems (Wang et al. 2020), so the `seen_attack` flag, which is by attack ID, marks them unseen; per-attack analysis must note this. ASV score files exist for dev/eval (min t-DCF possible). `attribution.txt` does not state a licence. | Renaming paths in config |
| D-22 | 2026-12-04 | Keep E09a/E09b (silence ablation) as planned | EDA confirms the silence shortcut (`reports/eda/silence_summary.csv`, 1000 utts/class/split): median leading silence bonafide vs spoof is 0.73 vs 0.34 s (train) and 0.73 vs 0.03 s (eval), while In-the-Wild reverses it (0.00 vs 0.23 s). A model that learns "long leading silence = bonafide" should fail on ITW, which is what E09 tests. Manifests store audio paths relative to the repo root so the committed CSVs are portable | Dropping E09 |

## Pending verifications (resolve and log as new D-entries)
- [ ] Python 3.11 venv recreated; `requirements.lock.txt` generated
- [ ] PyTorch wheel supports `sm_61` on the GTX 1070
- [x] Waveform cache: train 2.78 GB, dev 2.77 GB, eval 7.08 GB, itw 4.36 GB (17.0 GB, `cache/wave/meta.json` per split); 50-utt spot check per split: ASVspoof bit-exact, ITW max abs error 1.5e-5 (float32 → int16), no clipping
- [x] Download links checked 2026-12-03: Zenodo `LA.zip` 7,640,952,520 B (record 6906306, same file on Edinburgh DataShare); HF `release_in_the_wild.zip` 8,161,489,023 B
- [x] Exact LA.zip folder and protocol names; protocol column order (D-21)
- [x] ITW `meta.csv` column names, label strings, sample rate (D-21)
- [ ] ITW licence (Apache 2.0 vs CC-BY-SA-4.0)
- [x] ASV score files present for min t-DCF (D-21)
- [ ] RawNet2 block details (Tak et al. 2021)
- [ ] WavLM-base fits in 8 GB at 4 s, batch ≥ 8
- [ ] "Speech is Silver, Silence is Golden" citation details
- [ ] One-epoch timing for E01 → adjust the compute plan
