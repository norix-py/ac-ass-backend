#!/bin/sh
# Production entrypoint: dirs, secret checks, optional ML warmup, then API.
# Batch workers start in-process with the API (ThreadPoolExecutor).
set -eu

ART="${AUTOACE_ARTIFACTS_DIR:-/app/artifacts}"
MODELS="${AUTOACE_MODEL_CACHE:-/models}"

mkdir -p \
  "$ART" \
  "$ART/batches" \
  "$ART/experiments" \
  "$ART/evaluation" \
  "$ART/model_selection" \
  "$ART/benchmark" \
  "$MODELS" \
  "$MODELS/transformers" \
  "$MODELS/hub" \
  "$MODELS/xdg" \
  "$MODELS/torch"

export HF_HOME="${HF_HOME:-$MODELS}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$MODELS/transformers}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$MODELS/hub}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$MODELS/xdg}"
export TORCH_HOME="${TORCH_HOME:-$MODELS/torch}"
export AUTOACE_MODEL_CACHE="$MODELS"

# Fail fast in production if secrets are misconfigured (Settings also validates).
if [ "${AUTOACE_APP_ENV:-}" = "production" ]; then
  if [ -z "${AUTOACE_AUTH_PASSWORD_HASH:-}" ]; then
    echo "ERROR: AUTOACE_AUTH_PASSWORD_HASH is required when AUTOACE_APP_ENV=production" >&2
    exit 1
  fi
  if [ -z "${AUTOACE_SESSION_SECRET:-}" ] || [ "${#AUTOACE_SESSION_SECRET}" -lt 32 ]; then
    echo "ERROR: AUTOACE_SESSION_SECRET must be set (>=32 chars) in production" >&2
    exit 1
  fi
  if [ "${AUTOACE_SESSION_SECRET}" = "autoace-dev-session-secret-change-me" ]; then
    echo "ERROR: Refuse default AUTOACE_SESSION_SECRET in production" >&2
    exit 1
  fi
fi

# Optional: download models into the persistent cache before accepting traffic.
# Skips network when the cache marker exists (volume survives restarts).
if [ "${AUTOACE_PRELOAD_MODELS_ON_START:-1}" = "1" ]; then
  if [ "${AUTOACE_LINGUISTIC_ENABLED:-true}" = "true" ] || [ "${AUTOACE_ACOUSTIC_SER_ENABLED:-true}" = "true" ]; then
    if [ -f "$MODELS/.autoace_models_ready" ]; then
      echo "Entrypoint: model cache ready under $MODELS (skip download)" >&2
    else
      echo "Entrypoint: downloading models into $MODELS (first start)" >&2
      python /app/scripts/preload_models.py || {
        echo "ERROR: model preload failed — System D cannot start without providers" >&2
        exit 1
      }
      touch "$MODELS/.autoace_models_ready"
    fi
  fi
fi

# Single uvicorn worker: batch ThreadPoolExecutor state lives in-process.
exec uvicorn app.main:app \
  --host "${AUTOACE_HOST:-0.0.0.0}" \
  --port "${AUTOACE_PORT:-8000}" \
  --proxy-headers \
  --forwarded-allow-ips "${AUTOACE_FORWARDED_ALLOW_IPS:-*}" \
  --workers 1
