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

## Pending verifications (resolve and log as new D-entries)
- [ ] PyTorch wheel supports `sm_61` on the GTX 1070
- [ ] Exact LA.zip folder and protocol names; protocol column order
- [ ] ITW `meta.csv` column names, label strings, sample rate
- [ ] ITW licence (Apache 2.0 vs CC-BY-SA-4.0)
- [ ] ASV score files present for min t-DCF
- [ ] RawNet2 block details (Tak et al. 2021)
- [ ] WavLM-base fits in 8 GB at 4 s, batch ≥ 8
- [ ] "Speech is Silver, Silence is Golden" citation details
- [ ] One-epoch timing for E01 → adjust the compute plan
