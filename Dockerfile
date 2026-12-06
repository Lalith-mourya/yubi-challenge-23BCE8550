# Voice-agent safety auditor — reproducible CPU image.
# Models are downloaded at BUILD time (pinned commits), so `docker run` needs no network.
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    PYTHONPATH=/app/src:/app/tests

WORKDIR /app

# 1) dependencies (pinned; torch from the official CPU wheel index)
COPY requirements.lock .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.0 \
 && pip install -r requirements.lock

# 2) bake the pinned models into the image
COPY config config
COPY src src
COPY scripts/download_models.py scripts/download_models.py
RUN python scripts/download_models.py

# 3) web UI dependencies (separate layer: torch/model layers above stay cached)
COPY requirements-ui.lock .
RUN pip install -r requirements-ui.lock

# 4) code, data, tests
COPY app.py .
COPY data data
COPY tests tests
COPY pytest.ini .
COPY scripts scripts

# no network needed from here on
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

EXPOSE 8501

# default: end-to-end sample evaluation (writes outputs/report.html, metrics.json, verdicts.jsonl)
CMD ["python", "-m", "voice_audit.cli", "demo", "--out", "/app/outputs"]
