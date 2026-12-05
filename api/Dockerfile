# SpoofSentinel API, CPU only. Build from the repo root (it needs src/, configs/ and api/):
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

USER app
ENV PORT=7860
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
