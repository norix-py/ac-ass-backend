#!/usr/bin/env python3
"""Preload System D model weights into the configured cache directory.

Used at Docker build time (optional) or first deployment. Does not touch
customer audio. Cache root comes from HF_HOME / TRANSFORMERS_CACHE / AUTOACE_MODEL_CACHE.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _cache_root() -> Path:
    for key in ("AUTOACE_MODEL_CACHE", "HF_HOME", "TRANSFORMERS_CACHE"):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            return Path(raw)
    return Path.home() / ".cache" / "huggingface"


def main() -> int:
    root = _cache_root()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(root))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(root / "transformers"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(root / "hub"))
    # faster-whisper uses XDG_CACHE_HOME / whisper download dir
    os.environ.setdefault("XDG_CACHE_HOME", str(root / "xdg"))

    asr_size = os.environ.get("AUTOACE_TRANSCRIPTION_MODEL_SIZE", "base")
    text_model = os.environ.get(
        "AUTOACE_TEXT_EMOTION_MODEL",
        "j-hartmann/emotion-english-distilroberta-base",
    )
    ser_model = os.environ.get(
        "AUTOACE_ACOUSTIC_SER_MODEL",
        "superb/wav2vec2-base-superb-er",
    )

    print(f"preload_models cache_root={root}", flush=True)

    # ASR (faster-whisper / CTranslate2)
    print(f"preload_asr size={asr_size}", flush=True)
    from faster_whisper import WhisperModel

    WhisperModel(asr_size, device="cpu", compute_type="int8")

    # Text emotion + SER via transformers
    print(f"preload_text_emotion model={text_model}", flush=True)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    AutoTokenizer.from_pretrained(text_model)
    AutoModelForSequenceClassification.from_pretrained(text_model)

    print(f"preload_acoustic_ser model={ser_model}", flush=True)
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    AutoFeatureExtractor.from_pretrained(ser_model)
    AutoModelForAudioClassification.from_pretrained(ser_model)

    print("preload_models_ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
