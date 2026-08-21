"""Unit tests for inference timing and cost estimates."""

from __future__ import annotations

from pathlib import Path

from app.config.settings import Settings
from app.inference.orchestrator import clear_provider_cache, run_inference_on_path
from app.instrumentation.cost import (
    COST_CEILING_USD_PER_AUDIO_MINUTE,
    CostAssumptions,
    cost_from_measurement,
    cost_from_throughput,
)
from app.instrumentation.timing import PipelineTimings
from audio_fixtures import speech_like_bursts, write_wav


def test_rtf_and_cost_formula():
    # 6s wall for 60s audio => RTF 0.1 => 600 audio-min / wall-hour
    estimate = cost_from_measurement(
        wall_ms=6000.0,
        audio_duration_seconds=60.0,
        assumptions=CostAssumptions(machine_usd_per_hour=0.12, utilization=1.0),
        used_gpu=False,
    )
    assert abs(estimate.real_time_factor - 0.1) < 1e-9
    assert abs(estimate.audio_minutes_per_wall_hour - 600.0) < 1e-6
    # $0.12 / 600 = $0.0002 / audio-min
    assert abs(estimate.estimated_cost_per_audio_minute_usd - 0.0002) < 1e-9
    assert estimate.under_ceiling
    assert estimate.is_estimate


def test_throughput_cost_matches_wall_share():
    via_throughput = cost_from_throughput(
        machine_usd_per_hour=0.08,
        measured_audio_minutes_per_wall_hour=800.0,
        utilization=1.0,
    )
    assert via_throughput.estimated_cost_per_audio_minute_usd < COST_CEILING_USD_PER_AUDIO_MINUTE


def test_pipeline_timings_finalize_aggregates():
    timings = PipelineTimings(
        audio_duration_seconds=10.0,
        decode_ms=5.0,
        features_ms=7.0,
        noise_model_ms=3.0,
        quality_analysis_ms=2.0,
        overlap_ms=1.0,
        silence_ms=1.0,
        prosody_emotion_ms=4.0,
        fusion_ms=0.5,
        total_ms=25.0,
    ).finalize()
    assert timings.preprocessing_ms == 12.0
    assert timings.non_emotion_ms == 7.0
    assert timings.emotion_model_ms == 4.0
    assert abs(timings.real_time_factor - 0.0025) < 1e-9


def test_inference_meta_includes_timings_and_cost(tmp_path: Path):
    clear_provider_cache()
    path = write_wav(tmp_path / "clip.wav", speech_like_bursts(2.0), 16000)
    settings = Settings(
        artifacts_dir=tmp_path,
        app_env="test",
        auth_password="changeme",
        auth_password_hash="",
        linguistic_enabled=False,
        acoustic_ser_enabled=False,
    )
    payload = run_inference_on_path(path, settings=settings)
    meta = payload["meta"]
    assert "real_time_factor" in meta
    assert "timings" in meta
    assert meta["timings"]["noise_model_ms"] is not None
    assert meta["timings"]["quality_analysis_ms"] is not None
    assert meta["timings"]["fusion_ms"] is not None
    assert meta["cost"]["is_estimate"] is True
    assert meta["cost"]["estimated_cost_per_audio_minute_usd"] >= 0.0
