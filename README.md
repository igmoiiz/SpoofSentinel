# SpoofSentinel

Generalizable audio deepfake detection against unseen synthesis attacks. CS455 Deep Learning, Fall 2026.

**Live demo:** https://spoofsentinel.onrender.com (free tier: the first request after 15 min idle takes about a minute) · **Model:** https://huggingface.co/igmoiiz/SpoofSentinel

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

## API
```bash
python scripts/export_model.py --run runs/<run_id>      # copies the chosen run into api/model/
uvicorn api.main:app --host 0.0.0.0 --port 8000         # demo page at http://localhost:8000
curl -F "file=@clip.wav" http://localhost:8000/predict  # {"p_spoof": ..., "label": ..., ...}

docker build -f api/Dockerfile -t spoofsentinel .       # CPU image, from the repo root
docker run -p 8000:7860 spoofsentinel
```
Endpoints: `GET /health`, `GET /model-info`, `POST /predict` (multipart `file`, optional `?threshold=`), `GET /` (demo page). Interactive docs at `/docs`. No authentication: this is a course demo.

### Deploy on Render (free)
`render.yaml` describes a free Docker web service. On render.com: **New → Blueprint**, pick this GitHub repo, **Apply**. Render builds `api/Dockerfile` from a fresh clone, so the build downloads the checkpoint from the [Hugging Face mirror](https://huggingface.co/igmoiiz/SpoofSentinel) at a pinned revision and verifies its SHA-256; the small model files (`api/model/*.json`, `config.resolved.yaml`) are in git. The free instance (512 MB RAM, 0.1 CPU) sleeps after 15 min idle, so the first request after a pause takes about a minute. To serve another run: export it, upload its `best.pt` to the Hugging Face repo, and update `MODEL_URL` and `MODEL_SHA256` in `api/Dockerfile`.

## Data
Download both zips into `dataset/` at the repo root and unzip them there (see `docs/DATA.md`). ASVspoof 2019 LA: https://datashare.ed.ac.uk/handle/10283/3336 · In-the-Wild: https://huggingface.co/datasets/mueller91/In-The-Wild

## Data licences
- ASVspoof 2019 LA (Wang et al., 2020): Open Data Commons Attribution License (ODC-By).
- In-the-Wild (Müller et al., 2022): CC-BY-SA-4.0. The derived manifest `data/processed/manifests/itw.csv` is shared under the same licence.
- No audio is committed to this repository.
