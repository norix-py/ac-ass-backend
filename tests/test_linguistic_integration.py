"""Integration tests that require local model weights.

Skipped unless AUTOACE_RUN_MODEL_TESTS=1 and optional deps are installed.
These may download models on first run.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.audio.ingest import load_audio_clip
from app.config.settings import Settings
from audio_fixtures import speech_like_bursts, write_wav

RUN = os.environ.get("AUTOACE_RUN_MODEL_TESTS", "").strip() in {"1", "true", "yes"}


def _has_faster_whisper() -> bool:
    try:
        import faster_whisper  # noqa: F401

        return True
    except Exception:
        return False


def _has_transformers() -> bool:
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401

        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not RUN, reason="Set AUTOACE_RUN_MODEL_TESTS=1 to run model integration tests"),
]


@pytest.mark.skipif(not _has_faster_whisper(), reason="faster-whisper not installed")
def test_faster_whisper_transcribes_synthetic_speech_like(tmp_path: Path) -> None:
    from app.inference.linguistic.transcription import (
        FasterWhisperTranscriptionProvider,
        TranscriptionConfig,
    )

    path = write_wav(tmp_path / "speech.wav", speech_like_bursts(2.0), 16000)
    clip = load_audio_clip(
        path,
        settings=Settings(artifacts_dir=tmp_path, analysis_sample_rate=16000),
    )
    provider = FasterWhisperTranscriptionProvider(
        TranscriptionConfig(model_size="tiny", device="cpu", compute_type="int8", vad_filter=False)
    )
    result = provider.transcribe(clip)
    assert result.latency_ms > 0
    assert result.device in {"cpu", "cuda"}
    assert result.engine == "faster_whisper"
    # Synthetic bursts may yield empty or gibberish text; still a valid structure.
    assert isinstance(result.text, str)
    for seg in result.segments:
        assert seg.start_seconds is None or seg.end_seconds is None or seg.end_seconds >= seg.start_seconds


@pytest.mark.skipif(not _has_transformers(), reason="transformers/torch not installed")
def test_transformers_text_emotion_soft_mapping() -> None:
    from app.domain.schema import EmotionalTone
    from app.inference.linguistic.emotion_text import (
        TextEmotionConfig,
        TransformersTextEmotionProvider,
    )

    provider = TransformersTextEmotionProvider(
        TextEmotionConfig(
            model_name="j-hartmann/emotion-english-distilroberta-base",
            device="cpu",
            mapping_preset="default",
        )
    )
    evidence = provider.analyze_text(
        "I am so grateful and relieved that you fixed this for me. Thank you!"
    )
    assert evidence.latency_ms > 0
    assert abs(sum(evidence.probabilities.values()) - 1.0) < 1e-5
    assert set(evidence.probabilities) == {t.value for t in EmotionalTone}
    assert evidence.probabilities[EmotionalTone.SATISFIED.value] >= evidence.probabilities[
        EmotionalTone.DISTRESSED.value
    ]
    assert evidence.source_scores  # native labels present for calibration
