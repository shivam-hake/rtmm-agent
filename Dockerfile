# CPU image: Silero VAD + Moonshine ASR + Piper TTS run locally; VLM is grounded/Claude/Ollama.
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    RTA_MODELS_DIR=/models RTA_RUNS_DIR=/data/runs RTA_HOST=0.0.0.0 RTA_PORT=8000
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
# models are baked into the image layer so the container starts offline
COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py --models-dir /models
COPY rtagent rtagent
COPY web web
COPY bench bench
COPY tests tests
COPY pytest.ini .
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s CMD curl -fs http://127.0.0.1:8000/healthz || exit 1
CMD ["python", "-m", "rtagent"]
