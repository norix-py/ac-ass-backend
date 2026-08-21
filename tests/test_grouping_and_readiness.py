"""Tests for evaluation grouping + experiment provider readiness."""

from __future__ import annotations

from pathlib import Path

from app.config.settings import Settings
from app.evaluation.dataset import load_labeled_batch
from app.evaluation.grouping import infer_group_id, leave_one_group_out
from app.evaluation.provider_readiness import (
    ExperimentUnavailableError,
    assess_experiment_readiness,
    settings_for_experiment,
)
from app.evaluation.experiments import build_experiment_provider
from app.domain.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    PredictionResult,
)
from audio_fixtures import speech_like_bursts, write_wav


def _pred() -> PredictionResult:
    return PredictionResult(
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


def test_call_001_002_003_are_three_groups_in_batch(tmp_path: Path) -> None:
    batch = tmp_path / "labeled"
    batch.mkdir()
    for name in ("call_001.ogg", "call_002.ogg", "call_003.ogg"):
        # wav bytes with .ogg name still fine for grouping path tests via stem
        write_wav(batch / name.replace(".ogg", ".wav"), speech_like_bursts(0.4), 16000)
    # Use wav names matching stems under test by renaming convention in CSV
    import csv

    rows = [
        {"name": "call_001.wav", "result_json": _pred().model_dump_json()},
        {"name": "call_002.wav", "result_json": _pred().model_dump_json()},
        {"name": "call_003.wav", "result_json": _pred().model_dump_json()},
    ]
    with (batch / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "result_json"])
        writer.writeheader()
        writer.writerows(rows)

    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
    )
    loaded = load_labeled_batch(batch, settings=settings)
    assert loaded.n_groups == 3
    assert set(loaded.group_ids) == {"call_001", "call_002", "call_003"}
    assert len(leave_one_group_out(loaded.group_ids)) == 3


def test_segmented_files_group_only_with_explicit_id(tmp_path: Path) -> None:
    assert infer_group_id("call_001_part1.wav") != infer_group_id("call_001_part2.wav")
    assert infer_group_id("call_001_part1.wav", explicit="call_001") == "call_001"
    assert infer_group_id("call_001_part2.wav", explicit="CALL_001") == "call_001"

    batch = tmp_path / "labeled"
    batch.mkdir()
    write_wav(batch / "call_001_part1.wav", speech_like_bursts(0.3), 16000)
    write_wav(batch / "call_001_part2.wav", speech_like_bursts(0.3), 16000)
    import csv

    rows = [
        {
            "name": "call_001_part1.wav",
            "result_json": _pred().model_dump_json(),
            "group_id": "call_001",
        },
        {
            "name": "call_001_part2.wav",
            "result_json": _pred().model_dump_json(),
            "group_id": "call_001",
        },
    ]
    with (batch / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "result_json", "group_id"])
        writer.writeheader()
        writer.writerows(rows)

    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
    )
    loaded = load_labeled_batch(batch, settings=settings)
    assert loaded.n_groups == 1
    assert loaded.group_ids == ["call_001", "call_001"]


def test_system_b_unavailable_when_ser_forced_stub() -> None:
    settings = Settings(
        artifacts_dir=Path("/tmp/autoace-test-art"),
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
        acoustic_ser_enabled=True,
        acoustic_ser_engine="stub",
    )
    exp = settings_for_experiment(settings, attach_linguistic=False, attach_acoustic_ser=True)
    readiness = assess_experiment_readiness(
        letter="B",
        experiment_id="acoustic_emotion_only",
        attach_linguistic=False,
        attach_acoustic_ser=True,
        settings=exp,
    )
    assert readiness.ready is False
    assert "acoustic_ser" in readiness.providers_failed
    assert "stub" in " ".join(readiness.fallbacks_used).lower() or readiness.error

    try:
        build_experiment_provider(
            "acoustic_emotion_only",
            settings=settings,
            attach_linguistic=False,
            attach_acoustic_ser=True,
            require_ready=True,
        )
        raised = False
    except ExperimentUnavailableError:
        raised = True
    assert raised is True


def test_system_a_ready_without_optional_models() -> None:
    settings = Settings(
        artifacts_dir=Path("/tmp/autoace-test-art"),
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
        linguistic_enabled=False,
        acoustic_ser_enabled=False,
    )
    readiness = assess_experiment_readiness(
        letter="A",
        experiment_id="baseline_v1",
        attach_linguistic=False,
        attach_acoustic_ser=False,
        settings=settings,
    )
    assert readiness.ready is True
    assert readiness.providers_requested == ["prosody_baseline", "non_emotion"]
    assert readiness.providers_failed == []
