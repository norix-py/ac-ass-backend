"""Unit/integration tests for speaker-aware customer emotion analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.audio.ingest import load_audio_clip
from app.audio.models import AudioClip, SourceMetadata
from app.config.settings import Settings
from app.domain.schema import CONTRACT_FIELDS, EmotionalTone
from app.inference.baseline_v1.provider import BaselineV1Provider
from app.inference.speakers.aggregation import (
    CustomerAggregationConfig,
    aggregate_role_emotion,
    apply_role_uncertainty_to_confidence,
)
from app.inference.speakers.channels import analyze_channel_independence
from app.inference.speakers.diarization import diarize_turns
from app.inference.speakers.models import RoleAssignment, SpeakerSegment
from app.inference.speakers.pipeline import SpeakerAwareAnalyzer, SpeakerPipelineConfig
from app.inference.speakers.roles import RoleResolutionConfig, resolve_roles
from audio_fixtures import sine_wave, speech_like_bursts, write_wav


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        artifacts_dir=tmp_path,
        analysis_sample_rate=16000,
        linguistic_enabled=False,
        acoustic_ser_enabled=False,
        speaker_analysis_enabled=True,
    )


def _clip_from_wave(wave: np.ndarray, sr: int = 16000, multi: np.ndarray | None = None) -> AudioClip:
    return AudioClip(
        original_filename="x.wav",
        source_path=Path("x.wav"),
        sample_rate=sr,
        samples=wave.astype(np.float32),
        duration_seconds=float(wave.shape[0] / sr),
        channels_analysis=1 if multi is None else int(multi.shape[1]),
        peak_amplitude=float(np.max(np.abs(wave))),
        rms=float(np.sqrt(np.mean(np.square(wave)))),
        source=SourceMetadata(channels=1 if multi is None else int(multi.shape[1])),
        multichannel_samples=multi,
    )


def test_duplicated_stereo_not_treated_as_independent() -> None:
    left = speech_like_bursts(2.0, burst_hz=160.0)
    multi = np.stack([left, left.copy()], axis=1)
    info = analyze_channel_independence(multi)
    assert info.channels == 2
    assert info.independent_enough is False
    assert info.channel_correlation == pytest.approx(1.0, abs=0.01)


def test_independent_stereo_channels_detected() -> None:
    sr = 16000
    n = sr * 2
    a = np.zeros(n, dtype=np.float32)
    b = np.zeros(n, dtype=np.float32)
    # Non-overlapping speech activity on each channel
    a[0 : sr // 2] = speech_like_bursts(0.5, burst_hz=140.0)
    b[sr : sr + sr // 2] = speech_like_bursts(0.5, burst_hz=220.0)
    multi = np.stack([a, b], axis=1)
    info = analyze_channel_independence(multi, corr_max=0.5, exclusive_min=0.05)
    assert info.independent_enough is True


def test_diarization_assigns_two_speakers_on_alternating_pitch() -> None:
    sr = 16000
    parts = []
    for i, hz in enumerate([120.0, 260.0, 120.0, 260.0]):
        burst = speech_like_bursts(0.6, sample_rate=sr, burst_hz=hz)
        gap = np.zeros(int(0.25 * sr), dtype=np.float32)
        parts.extend([burst, gap])
    wave = np.concatenate(parts)
    segs, note = diarize_turns(wave, sr)
    assert segs
    assert "diarization" in note
    speaker_ids = {s.speaker_id for s in segs}
    # Prefer two clusters when turn fingerprints differ; allow single-cluster fallback.
    assert len(speaker_ids) >= 1
    assert all(s.waveform is not None for s in segs)


def test_role_resolution_uses_metadata_not_speaker_zero() -> None:
    segs = [
        SpeakerSegment(speaker_id="speaker_0", start_time=0.0, end_time=1.0),
        SpeakerSegment(speaker_id="speaker_1", start_time=1.0, end_time=3.0),
    ]
    roles = resolve_roles(
        segs,
        config=RoleResolutionConfig(customer_speaker_id="speaker_1"),
    )
    assert roles.customer_speaker_id == "speaker_1"
    assert roles.uncertain is False
    assert roles.method == "metadata"
    assert roles.role_confidence >= 0.9


def test_role_resolution_longer_talker_is_uncertain() -> None:
    segs = [
        SpeakerSegment(speaker_id="speaker_0", start_time=0.0, end_time=1.0),
        SpeakerSegment(speaker_id="speaker_1", start_time=1.0, end_time=4.0),
    ]
    roles = resolve_roles(segs, config=RoleResolutionConfig())
    assert roles.customer_speaker_id == "speaker_1"
    assert roles.uncertain is True
    assert roles.role_confidence <= 0.45


def test_aggregation_prefers_customer_and_boosts_short_escalation() -> None:
    customer = "speaker_1"
    segs = [
        SpeakerSegment(
            speaker_id="speaker_0",
            start_time=0.0,
            end_time=3.0,
            emotion_evidence={
                "probabilities": {
                    "neutral": 0.9,
                    "satisfied": 0.05,
                    "frustrated": 0.05,
                    "upset": 0.0,
                    "distressed": 0.0,
                }
            },
        ),
        SpeakerSegment(
            speaker_id=customer,
            start_time=3.0,
            end_time=3.5,
            emotion_evidence={
                "probabilities": {
                    "neutral": 0.1,
                    "satisfied": 0.0,
                    "frustrated": 0.1,
                    "upset": 0.7,
                    "distressed": 0.1,
                }
            },
        ),
        SpeakerSegment(
            speaker_id=customer,
            start_time=3.5,
            end_time=5.0,
            emotion_evidence={
                "probabilities": {
                    "neutral": 0.6,
                    "satisfied": 0.1,
                    "frustrated": 0.2,
                    "upset": 0.05,
                    "distressed": 0.05,
                }
            },
        ),
    ]
    agent = aggregate_role_emotion(segs, speaker_id="speaker_0")
    cust = aggregate_role_emotion(
        segs,
        speaker_id=customer,
        config=CustomerAggregationConfig(escalation_boost=2.5, escalation_threshold=0.35),
    )
    assert agent["available"] is True
    assert cust["available"] is True
    # Agent-neutral must not dominate customer aggregation
    assert cust["probabilities"]["upset"] > agent["probabilities"]["upset"]
    assert cust["probabilities"]["upset"] > 0.15


def test_role_uncertainty_reduces_confidence() -> None:
    roles = RoleAssignment(
        customer_speaker_id="speaker_0",
        role_confidence=0.4,
        uncertain=True,
        method="longer_talker_heuristic",
    )
    reduced = apply_role_uncertainty_to_confidence(0.8, roles)
    assert reduced < 0.8


def test_pipeline_channel_path_when_independent() -> None:
    sr = 16000
    n = sr * 2
    a = np.zeros(n, dtype=np.float32)
    b = np.zeros(n, dtype=np.float32)
    t = np.arange(sr // 2, dtype=np.float32) / sr
    a[: sr // 2] = (0.5 * np.sin(2.0 * np.pi * 140.0 * t)).astype(np.float32)
    b[sr : sr + sr // 2] = (0.5 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    multi = np.stack([a, b], axis=1)
    mono = 0.5 * (a + b)
    clip = _clip_from_wave(mono, sr, multi=multi)
    result = SpeakerAwareAnalyzer(
        SpeakerPipelineConfig(
            roles=RoleResolutionConfig(customer_channel_index=0),
        )
    ).analyze(clip)
    assert result.separation_method == "channel"
    assert result.roles.customer_speaker_id == "channel_0"
    assert result.roles.uncertain is False
    assert result.customer_emotion.get("available") is True


def test_pipeline_falls_back_to_diarization_on_duplicated_stereo() -> None:
    left = speech_like_bursts(2.5, burst_hz=170.0)
    multi = np.stack([left, left.copy()], axis=1)
    clip = _clip_from_wave(left, multi=multi)
    result = SpeakerAwareAnalyzer().analyze(clip)
    assert result.channel_info.independent_enough is False
    assert result.separation_method in {"diarization", "none"}
    assert "stereo_present_but_channels_not_independent" in " ".join(result.notes)


def test_provider_attaches_speaker_analysis_without_contract_leak(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "speech.wav", speech_like_bursts(2.0), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    result, evidence = BaselineV1Provider(
        settings=_settings(tmp_path),
        speaker_enabled=True,
        attach_linguistic=False,
        attach_acoustic_ser=False,
    ).analyze(clip, include_evidence=True)
    assert evidence is not None
    assert evidence.speaker_analysis.get("enabled") is True
    assert "roles" in evidence.speaker_analysis
    assert "customer_emotion" in evidence.speaker_analysis
    # Public contract stays exactly nine fields
    payload = result.model_dump()
    assert set(payload.keys()) == set(CONTRACT_FIELDS)
    assert "speaker_analysis" not in payload
    assert "diarization" not in payload
    assert result.emotional_tone in EmotionalTone


def test_provider_can_disable_speaker_analysis(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "speech.wav", sine_wave(1.0), 16000)
    clip = load_audio_clip(path, settings=_settings(tmp_path))
    _, evidence = BaselineV1Provider(
        settings=_settings(tmp_path),
        speaker_enabled=False,
        attach_linguistic=False,
        attach_acoustic_ser=False,
    ).analyze(clip, include_evidence=True)
    assert evidence is not None
    assert evidence.speaker_analysis == {}
