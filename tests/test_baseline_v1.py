from pathlib import Path

import numpy as np
import pytest

from app.audio.ingest import load_audio_clip
from app.config.settings import Settings
from app.domain.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalTone,
    PredictionResult,
)
from app.inference.baseline_v1.provider import BaselineV1Provider
from app.inference.orchestrator import run_inference_on_path
from audio_fixtures import (
    clipped_waveform,
    low_volume_signal,
    silence,
    sine_wave,
    speech_like_bursts,
    white_noise,
    write_wav,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        artifacts_dir=tmp_path,
        analysis_sample_rate=16000,
        inference_provider="baseline_v1",
        # Shorter silence threshold for synthetic 1–2s fixtures
        baseline_long_silence_seconds=0.4,
    )


def test_provider_returns_valid_contract(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "sine.wav", sine_wave(1.0), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result, evidence = BaselineV1Provider().analyze(clip, include_evidence=True)
    PredictionResult.model_validate(result.to_contract_dict())
    assert evidence is not None
    assert "snr_db" in evidence.to_debug_dict()
    assert "prosody" in evidence.to_debug_dict()
    assert "component_scores" in evidence.to_debug_dict()
    assert evidence.component_scores.get("loudness_used_for_tone") == 0.0


def test_external_output_hides_evidence_by_default(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "sine.wav", sine_wave(0.8), 16000)
    payload = run_inference_on_path(path, settings=_settings(tmp_path), include_evidence=False)
    assert "result" in payload
    assert "evidence" not in payload
    assert set(payload["result"]) == {
        "emotional_tone",
        "emotional_intensity",
        "background_noise_present",
        "background_noise_type",
        "background_noise_severity",
        "audio_quality",
        "speaker_overlap_present",
        "long_silence_present",
        "confidence",
    }
    assert payload["meta"]["runtime_ms"] >= 0


def test_loud_sine_is_not_distressed(tmp_path: Path) -> None:
    """Loudness alone must not imply anger/distress."""
    path = write_wav(tmp_path / "loud.wav", sine_wave(1.0, amplitude=0.95), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result, evidence = BaselineV1Provider().analyze(clip, include_evidence=True)
    assert result.emotional_tone is EmotionalTone.NEUTRAL
    assert result.emotional_tone is not EmotionalTone.DISTRESSED
    assert result.emotional_tone is not EmotionalTone.UPSET
    assert evidence is not None
    assert evidence.peak > 0.9


def test_silence_flags_long_silence(tmp_path: Path) -> None:
    from app.inference.baseline_v1.thresholds import BaselineThresholds

    path = write_wav(tmp_path / "silence.wav", silence(1.5), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result, _ = BaselineV1Provider(
        thresholds=BaselineThresholds(long_silence_seconds=0.4)
    ).analyze(clip)
    assert result.long_silence_present is True
    assert result.emotional_tone is EmotionalTone.NEUTRAL


def test_white_noise_marks_background_noise(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "noise.wav", white_noise(1.5, amplitude=0.35), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result, evidence = BaselineV1Provider().analyze(clip, include_evidence=True)
    assert result.background_noise_present is True
    assert result.background_noise_severity is not BackgroundNoiseSeverity.NONE
    assert result.background_noise_type != ""
    assert evidence is not None
    assert evidence.spectral_flatness > 0.2


def test_clean_sine_is_not_background_noise(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "clean.wav", sine_wave(1.0, amplitude=0.4), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result, evidence = BaselineV1Provider().analyze(clip, include_evidence=True)
    assert result.background_noise_present is False
    assert result.background_noise_type == ""
    assert result.background_noise_severity is BackgroundNoiseSeverity.NONE
    assert evidence is not None
    assert evidence.spectral_flatness < 0.35


def test_clipped_impairs_quality_without_forcing_noise(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "clipped.wav", clipped_waveform(1.0), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result, evidence = BaselineV1Provider().analyze(clip, include_evidence=True)
    assert result.audio_quality in {
        AudioQuality.SLIGHTLY_IMPAIRED,
        AudioQuality.SEVERELY_IMPAIRED,
    }
    assert evidence is not None
    assert evidence.clipping_ratio > 0.0
    # Quality impairment must not automatically invent emotional distress.
    assert result.emotional_tone is EmotionalTone.NEUTRAL


def test_speech_like_runs_and_preserves_filename(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "call_001.wav", speech_like_bursts(2.0), 16000)
    payload = run_inference_on_path(
        path,
        settings=_settings(tmp_path),
        include_evidence=True,
    )
    assert payload["name"] == "call_001.wav"
    assert "evidence" in payload
    assert payload["result"]["confidence"] <= 1.0


def test_low_volume_is_quality_not_emotion(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "quiet.wav", low_volume_signal(1.0), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result, _ = BaselineV1Provider().analyze(clip)
    assert result.emotional_tone is EmotionalTone.NEUTRAL


def test_fusion_invariants_when_noise_absent(tmp_path: Path) -> None:
    # Near-silence with tiny tone: expect no meaningful noise packaging.
    wave = silence(1.0) 
    wave[1000:5000] = 0.002 * np.sin(2 * np.pi * 200 * np.arange(4000) / 16000)
    path = write_wav(tmp_path / "tiny.wav", wave.astype(np.float32), 16000)
    payload = run_inference_on_path(path, settings=_settings(tmp_path))
    result = payload["result"]
    if result["background_noise_present"] is False:
        assert result["background_noise_type"] == ""
        assert result["background_noise_severity"] == "none"
