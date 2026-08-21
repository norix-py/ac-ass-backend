# System D production image — self-contained ML stack (Python 3.12).
# Does NOT copy host .venv / labeled audio. Models live under /models (volume or baked).

ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Persistent / build-time model cache (no customer audio here).
ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AUTOACE_ARTIFACTS_DIR=/app/artifacts \
    AUTOACE_DATABASE_URL=sqlite:////app/artifacts/app.db \
    AUTOACE_HOST=0.0.0.0 \
    AUTOACE_PORT=8000 \
    AUTOACE_MODEL_CACHE=/models \
    HF_HOME=/models \
    TRANSFORMERS_CACHE=/models/transformers \
    HUGGINGFACE_HUB_CACHE=/models/hub \
    XDG_CACHE_HOME=/models/xdg \
    TORCH_HOME=/models/torch

RUN mkdir -p /models /app/artifacts

# Core API deps (non-ML) from package metadata.
COPY pyproject.toml /app/pyproject.toml
COPY app /app/app
COPY requirements-prod-ml.txt /app/requirements-prod-ml.txt
COPY scripts/preload_models.py /app/scripts/preload_models.py
COPY docker-entrypoint.sh /docker-entrypoint.sh

# PyTorch CPU wheel (pinned) from official index, then ML pins, then the app.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.2.2 \
    && pip install --no-cache-dir -r /app/requirements-prod-ml.txt \
    && pip install --no-cache-dir . \
    && chmod +x /docker-entrypoint.sh \
    && python -c "import sys,torch,transformers,numpy,scipy,faster_whisper; \
print('python', sys.version.split()[0]); \
print('torch', torch.__version__); \
print('transformers', transformers.__version__); \
print('numpy', numpy.__version__); \
print('scipy', scipy.__version__); \
print('faster_whisper', faster_whisper.__version__)"

# Optional: bake weights into the image (larger image; no first-boot download).
# Default off — prefer mounting volume autoace_models at /models (survives restarts).
ARG PRELOAD_MODELS=0
RUN if [ "$PRELOAD_MODELS" = "1" ]; then \
      python /app/scripts/preload_models.py; \
    else \
      echo "PRELOAD_MODELS=0 — models load into /models volume on first warmup"; \
    fi

EXPOSE 8000

# Liveness only — ML readiness is gated by /ready (long start_period for warmup).
HEALTHCHECK --interval=20s --timeout=10s --start-period=300s --retries=8 \
  CMD curl -fsS "http://127.0.0.1:${AUTOACE_PORT:-8000}/health" || exit 1

ENTRYPOINT ["/docker-entrypoint.sh"]
