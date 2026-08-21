"""Strict model mode — experiments must not silently fall back to baseline."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config.settings import Settings
from app.inference.acoustic_ser.engine import AcousticSerConfig
from app.inference.acoustic_ser.provider import AcousticSerProvider
from app.inference.baseline_v1.provider import BaselineV1Provider
from app.evaluation.provider_readiness import settings_for_experiment
from app.audio.ingest import load_audio_clip
from audio_fixtures import speech_like_bursts, write_wav


class _BoomEngine:
    name = "boom_ser"

    def predict_native(self, segment):  # noqa: ANN001
        raise RuntimeError("model exploded")


def test_acoustic_ser_strict_raises_instead_of_fallback(tmp_path: Path):
    provider = AcousticSerProvider(
        config=AcousticSerConfig(enabled=True, engine="stub"),
        engine=_BoomEngine(),  # type: ignore[arg-type]
        strict=True,
    )
    path = write_wav(tmp_path / "x.wav", speech_like_bursts(0.5), 16000)
    settings = Settings(
        artifacts_dir=tmp_path,
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
    )
    clip = load_audio_clip(path, settings=settings)
    with pytest.raises(RuntimeError, match="strict mode"):
        provider.analyze(clip)


def test_acoustic_ser_non_strict_still_falls_back(tmp_path: Path):
    provider = AcousticSerProvider(
        config=AcousticSerConfig(enabled=True, engine="stub"),
        engine=_BoomEngine(),  # type: ignore[arg-type]
        strict=False,
    )
    path = write_wav(tmp_path / "x.wav", speech_like_bursts(0.5), 16000)
    settings = Settings(
        artifacts_dir=tmp_path,
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
    )
    clip = load_audio_clip(path, settings=settings)
    result = provider.analyze(clip)
    assert result.fallback is True


def test_baseline_strict_rejects_ser_fallback_result(tmp_path: Path):
    settings = Settings(
        artifacts_dir=tmp_path,
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
        acoustic_ser_enabled=True,
        acoustic_ser_engine="stub",
        strict_models=True,
    )

    class _FallbackSer:
        def analyze(self, clip):  # noqa: ANN001
            from app.domain.schema import EmotionalTone
            from app.inference.acoustic_ser.models import AcousticSerResult, empty_tone_probs

            probs = empty_tone_probs()
            probs[EmotionalTone.NEUTRAL.value] = 1.0
            return AcousticSerResult(
                aggregated_probabilities=probs,
                aggregated_prediction="neutral",
                provider_confidence=0.1,
                fallback=True,
                fallback_reason="forced",
            )

        def attach_to_evidence(self, evidence, result):  # noqa: ANN001
            return evidence

    provider = BaselineV1Provider(
        settings=settings,
        attach_acoustic_ser=True,
        strict_models=True,
        acoustic_ser_provider=_FallbackSer(),
    )
    path = write_wav(tmp_path / "t.wav", speech_like_bursts(0.6), 16000)
    clip = load_audio_clip(path, settings=settings)
    with pytest.raises(RuntimeError, match="fallback"):
        provider.analyze(clip)


def test_settings_for_experiment_enables_strict_flag():
    base = Settings(
        artifacts_dir=Path("/tmp"),
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
        strict_models=False,
    )
    exp = settings_for_experiment(
        base,
        attach_linguistic=True,
        attach_acoustic_ser=True,
        strict_models=True,
    )
    assert exp.strict_models is True
    assert exp.linguistic_enabled is True
    assert exp.acoustic_ser_enabled is True
