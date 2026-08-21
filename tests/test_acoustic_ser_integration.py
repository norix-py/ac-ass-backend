"""Optional integration test for acoustic SER weights.

Skipped unless AUTOACE_RUN_MODEL_TESTS=1 and transformers/torch are installed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.audio.ingest import load_audio_clip
from app.config.settings import Settings
from audio_fixtures import speech_like_bursts, write_wav

RUN = os.environ.get("AUTOACE_RUN_MODEL_TESTS", "").strip() in {"1", "true", "yes"}


def _has_transformers() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not RUN, reason="Set AUTOACE_RUN_MODEL_TESTS=1 to run model integration tests"),
    pytest.mark.skipif(not _has_transformers(), reason="transformers/torch not installed"),
]


def test_transformers_acoustic_ser_loads_and_maps(tmp_path: Path) -> None:
    from app.domain.schema import EmotionalTone
    from app.inference.acoustic_ser.engine import AcousticSerConfig, TransformersAcousticSerEngine
    from app.inference.acoustic_ser.provider import AcousticSerProvider
    from app.audio.segment import SegmentConfig

    path = write_wav(tmp_path / "speech.wav", speech_like_bursts(2.0), 16000)
    clip = load_audio_clip(path, settings=Settings(artifacts_dir=tmp_path, analysis_sample_rate=16000))
    config = AcousticSerConfig(
        enabled=True,
        engine="transformers",
        model_name="superb/wav2vec2-base-superb-er",
        device="cpu",
        mapping_preset="superb_er",
    )
    provider = AcousticSerProvider(
        config=config,
        engine=TransformersAcousticSerEngine(config),
        segment_config=SegmentConfig(
            enabled=True,
            max_duration_seconds=2.0,
            hop_seconds=2.0,
            min_duration_seconds=0.5,
            boundary_guard_seconds=0.0,
        ),
    )
    result = provider.analyze(clip)
    assert result.fallback is False
    assert set(result.aggregated_probabilities) == {t.value for t in EmotionalTone}
    assert "neu" not in result.aggregated_probabilities
    assert result.latency_ms > 0
