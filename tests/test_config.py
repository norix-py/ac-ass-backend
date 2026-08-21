from pathlib import Path

from pydantic import ValidationError

from app.config.settings import Settings, get_settings
from app.domain.schema import (
    AnalysisResult,
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
)


def test_get_settings_loads_from_environment() -> None:
    settings = get_settings()
    assert settings.app_env == "test"
    assert settings.artifacts_dir.exists()
    assert settings.log_level == "INFO"
    assert settings.inference_enabled is True
    assert settings.inference_provider == "baseline_v1"
    assert ".wav" in settings.allowed_extension_list
    assert "http://localhost:5173" in settings.cors_origin_list


def test_settings_from_explicit_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AUTOACE_APP_NAME", "Unit Test Analyzer")
    monkeypatch.setenv("AUTOACE_PORT", "9000")
    monkeypatch.setenv("AUTOACE_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("AUTOACE_LOG_LEVEL", "debug")
    settings = Settings()
    assert settings.app_name == "Unit Test Analyzer"
    assert settings.port == 9000
    assert settings.log_level == "DEBUG"
    settings.ensure_runtime_dirs()
    assert (tmp_path / "batches").is_dir()


def test_invalid_log_level_rejected(monkeypatch) -> None:
    monkeypatch.setenv("AUTOACE_LOG_LEVEL", "verbose")
    try:
        Settings()
        raised = False
    except ValidationError:
        raised = True
    assert raised


def test_analysis_result_invariants_when_no_noise() -> None:
    result = AnalysisResult(
        emotional_tone=EmotionalTone.NEUTRAL,
        emotional_intensity=EmotionalIntensity.LOW,
        background_noise_present=False,
        background_noise_type="",
        background_noise_severity=BackgroundNoiseSeverity.NONE,
        audio_quality=AudioQuality.CLEAR,
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=0.5,
    )
    assert result.background_noise_type == ""


def test_analysis_result_rejects_noise_type_without_presence() -> None:
    try:
        AnalysisResult(
            emotional_tone=EmotionalTone.NEUTRAL,
            emotional_intensity=EmotionalIntensity.LOW,
            background_noise_present=False,
            background_noise_type="office chatter",
            background_noise_severity=BackgroundNoiseSeverity.NONE,
            audio_quality=AudioQuality.CLEAR,
            speaker_overlap_present=False,
            long_silence_present=False,
            confidence=0.5,
        )
        raised = False
    except ValidationError:
        raised = True
    assert raised
