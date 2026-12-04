# SpoofSentinel

Generalizable audio deepfake detection against unseen synthesis attacks. CS455 Deep Learning, Fall 2026.

Start with `CLAUDE.md`, then the `docs/` folder in the order listed there.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
# install a torch build supporting your GPU first (see requirements.txt header)
pip install -r requirements.txt   # or requirements.lock.txt for exact versions
pip install -e . --no-deps        # makes `spoofsentinel` importable
python scripts/verify_env.py
python scripts/build_manifests.py --cfg configs/base.yaml
python scripts/run_eda.py --cfg configs/base.yaml
python scripts/cache_waveforms.py --cfg configs/base.yaml
python -m spoofsentinel.train --cfg configs/experiments/E01.yaml
```

## Data
Download both zips into `dataset/` at the repo root and unzip them there (see `docs/DATA.md`). ASVspoof 2019 LA: https://datashare.ed.ac.uk/handle/10283/3336 · In-the-Wild: https://huggingface.co/datasets/mueller91/In-The-Wild

## Data licences
- ASVspoof 2019 LA (Wang et al., 2020): Open Data Commons Attribution License (ODC-By).
- In-the-Wild (Müller et al., 2022): CC-BY-SA-4.0. The derived manifest `data/processed/manifests/itw.csv` is shared under the same licence.
- No audio is committed to this repository.
