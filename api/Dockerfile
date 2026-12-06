# SpoofSentinel API, CPU only. Build from the repo root (it needs src/, configs/ and api/).
# Render builds it from render.yaml; locally:
#   python scripts/export_model.py --run runs/<run_id>
#   docker build -f api/Dockerfile -t spoofsentinel .
#   docker run -p 8000:7860 spoofsentinel        → http://localhost:8000
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home app
WORKDIR /home/app/spoofsentinel

COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY pyproject.toml ./
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .

COPY configs/base.yaml configs/base.yaml
COPY api/ api/

# The checkpoint is not in git (too large). A local build uses api/model/best.pt from
# scripts/export_model.py; a build from a fresh clone (Render) downloads the same file from the
# Hugging Face mirror at a pinned revision and checks its SHA-256.
ARG MODEL_URL=https://huggingface.co/igmoiiz/SpoofSentinel/resolve/c191a1971d915f3b6fc639ae553ac6156d05ac7a/api/model/best.pt
ARG MODEL_SHA256=8bed611e41cac8bf7c9bba340cffb6c5207e7bb1459ce3c3dabf0dd39a684b52
RUN test -f api/model/best.pt || ( \
      python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], 'api/model/best.pt')" "$MODEL_URL" \
      && echo "$MODEL_SHA256  api/model/best.pt" | sha256sum -c - )

USER app
ENV PORT=7860
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
