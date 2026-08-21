"""Tests for the central fusion / calibration engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.audio.ingest import load_audio_clip
from app.config.settings import Settings
from app.domain.internals import (
    EmotionPartial,
    NoisePartial,
    OverlapPartial,
    QualityPartial,
    SilencePartial,
)
from app.domain.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    PredictionResult,
)
from app.evaluation.metrics import evaluate_tone_predictions
from app.inference.baseline_v1.provider import BaselineV1Provider
from app.inference.evidence import InternalEvidence, ProsodyEvidence
from app.inference.fusion import (
    CalibrationConfig,
    EmotionSegment,
    EnsembleWeights,
    FusionEngine,
    aggregate_emotion_segments,
    fuse_emotion_votes,
)
from app.inference.fusion.emotion import ProviderVote, fuse_emotion
from audio_fixtures import sine_wave, write_wav


def _engine(config: CalibrationConfig | None = None) -> FusionEngine:
    return FusionEngine(config or CalibrationConfig())


def _base_partials(
    *,
    noise_present: bool = False,
    quality: AudioQuality = AudioQuality.CLEAR,
) -> tuple[NoisePartial, QualityPartial, OverlapPartial, SilencePartial]:
    if noise_present:
        noise = NoisePartial(
            present=True,
            noise_type="office chatter",
            severity=BackgroundNoiseSeverity.MEDIUM,
            confidence=0.7,
        )
    else:
        noise = NoisePartial(
            present=False,
            noise_type="",
            severity=BackgroundNoiseSeverity.NONE,
            confidence=0.7,
        )
    return (
        noise,
        QualityPartial(quality=quality, reasons=[], confidence=0.7),
        OverlapPartial(present=False, confidence=0.6),
        SilencePartial(present=False, longest_gap_seconds=0.2, confidence=0.6),
    )


def _neutral_prosody() -> EmotionPartial:
    return EmotionPartial(
        tone=EmotionalTone.NEUTRAL,
        intensity=EmotionalIntensity.LOW,
        distribution={
            "neutral": 0.7,
            "satisfied": 0.05,
            "frustrated": 0.1,
            "upset": 0.1,
            "distressed": 0.05,
        },
        confidence=0.55,
    )


def test_loudness_never_drives_tone() -> None:
    evidence_quiet = InternalEvidence(peak=0.1, rms_energy=0.05, prosody=ProsodyEvidence())
    evidence_loud = InternalEvidence(peak=0.99, rms_energy=0.8, prosody=ProsodyEvidence())
    prosody = _neutral_prosody()
    noise, quality, overlap, silence = _base_partials()

    engine = _engine()
    r1, _ = engine.fuse(
        emotion=prosody, noise=noise, quality=quality, overlap=overlap, silence=silence, evidence=evidence_quiet
    )
    r2, e2 = engine.fuse(
        emotion=prosody, noise=noise, quality=quality, overlap=overlap, silence=silence, evidence=evidence_loud
    )
    assert r1.emotional_tone == r2.emotional_tone
    assert e2.component_scores.get("loudness_used_for_tone") == 0.0
    assert e2.fusion.get("loudness_used_for_tone") == 0.0


def test_poor_quality_does_not_invent_noise() -> None:
    evidence = InternalEvidence()
    prosody = _neutral_prosody()
    noise, quality, overlap, silence = _base_partials(
        noise_present=False,
        quality=AudioQuality.SEVERELY_IMPAIRED,
    )
    result, _ = _engine().fuse(
        emotion=prosody,
        noise=noise,
        quality=quality,
        overlap=overlap,
        silence=silence,
        evidence=evidence,
    )
    assert result.background_noise_present is False
    assert result.background_noise_type == ""
    assert result.background_noise_severity is BackgroundNoiseSeverity.NONE
    assert result.audio_quality is AudioQuality.SEVERELY_IMPAIRED


def test_provider_disagreement_prefers_neutral_or_low_confidence() -> None:
    evidence = InternalEvidence(
        transcript_text="thanks so much",
        linguistic_emotion={
            "probabilities": {
                "neutral": 0.1,
                "satisfied": 0.7,
                "frustrated": 0.1,
                "upset": 0.05,
                "distressed": 0.05,
            }
        },
        acoustic_ser={
            "aggregated_probabilities": {
                "neutral": 0.05,
                "satisfied": 0.05,
                "frustrated": 0.1,
                "upset": 0.2,
                "distressed": 0.6,
            },
            "provider_confidence": 0.7,
            "fallback": False,
        },
        component_scores={"emotion_activation": 0.2},
    )
    prosody = _neutral_prosody()
    noise, quality, overlap, silence = _base_partials()
    result, updated = _engine().fuse(
        emotion=prosody,
        noise=noise,
        quality=quality,
        overlap=overlap,
        silence=silence,
        evidence=evidence,
    )
    # Contradictory positive vs escalated → neutral remains viable OR confidence drops.
    assert result.emotional_tone is EmotionalTone.NEUTRAL or result.confidence < 0.55
    assert updated.fusion["disagreement"] > 0.3


def test_distressed_requires_stronger_evidence_than_frustrated() -> None:
    # Mild negative mass should not clear distressed.
    mild = [
        ProviderVote(
            name="linguistic",
            distribution={
                "neutral": 0.3,
                "satisfied": 0.05,
                "frustrated": 0.4,
                "upset": 0.15,
                "distressed": 0.1,
            },
            reliability=0.4,
            available=True,
        ),
        ProviderVote(
            name="acoustic_ser",
            distribution={
                "neutral": 0.35,
                "satisfied": 0.05,
                "frustrated": 0.35,
                "upset": 0.15,
                "distressed": 0.1,
            },
            reliability=0.4,
            available=True,
        ),
    ]
    mild_partial, _ = fuse_emotion_votes(mild, config=CalibrationConfig())
    assert mild_partial.tone is not EmotionalTone.DISTRESSED

    strong = [
        ProviderVote(
            name="linguistic",
            distribution={
                "neutral": 0.05,
                "satisfied": 0.02,
                "frustrated": 0.1,
                "upset": 0.18,
                "distressed": 0.65,
            },
            reliability=0.45,
            available=True,
        ),
        ProviderVote(
            name="acoustic_ser",
            distribution={
                "neutral": 0.05,
                "satisfied": 0.02,
                "frustrated": 0.08,
                "upset": 0.2,
                "distressed": 0.65,
            },
            reliability=0.45,
            available=True,
        ),
    ]
    strong_partial, _ = fuse_emotion_votes(strong, config=CalibrationConfig())
    assert strong_partial.tone is EmotionalTone.DISTRESSED


def test_satisfied_needs_positive_evidence_not_absence_of_negative() -> None:
    # Residual "not negative" distribution must not become satisfied.
    votes = [
        ProviderVote(
            name="linguistic",
            distribution={
                "neutral": 0.55,
                "satisfied": 0.15,
                "frustrated": 0.15,
                "upset": 0.1,
                "distressed": 0.05,
            },
            reliability=0.4,
            available=True,
        ),
        ProviderVote(
            name="acoustic_ser",
            distribution={
                "neutral": 0.5,
                "satisfied": 0.12,
                "frustrated": 0.2,
                "upset": 0.1,
                "distressed": 0.08,
            },
            reliability=0.4,
            available=True,
        ),
    ]
    partial, _ = fuse_emotion_votes(votes, config=CalibrationConfig())
    assert partial.tone is not EmotionalTone.SATISFIED

    positive = [
        ProviderVote(
            name="linguistic",
            distribution={
                "neutral": 0.15,
                "satisfied": 0.7,
                "frustrated": 0.05,
                "upset": 0.05,
                "distressed": 0.05,
            },
            reliability=0.45,
            available=True,
        ),
        ProviderVote(
            name="acoustic_ser",
            distribution={
                "neutral": 0.2,
                "satisfied": 0.6,
                "frustrated": 0.1,
                "upset": 0.05,
                "distressed": 0.05,
            },
            reliability=0.4,
            available=True,
        ),
    ]
    pos_partial, _ = fuse_emotion_votes(positive, config=CalibrationConfig())
    assert pos_partial.tone is EmotionalTone.SATISFIED


def test_neutral_viable_when_evidence_weak() -> None:
    votes = [
        ProviderVote(
            name="prosody",
            distribution={
                "neutral": 0.4,
                "satisfied": 0.2,
                "frustrated": 0.2,
                "upset": 0.1,
                "distressed": 0.1,
            },
            reliability=0.2,
            available=True,
        )
    ]
    partial, trace = fuse_emotion_votes(votes, config=CalibrationConfig())
    assert partial.tone is EmotionalTone.NEUTRAL
    assert trace.entropy > 1.0 or partial.confidence < 0.7


def test_confidence_falls_on_disagreement_and_poor_quality() -> None:
    evidence = InternalEvidence(
        transcript_text="hello",
        linguistic_emotion={
            "probabilities": {
                "neutral": 0.1,
                "satisfied": 0.7,
                "frustrated": 0.1,
                "upset": 0.05,
                "distressed": 0.05,
            }
        },
        acoustic_ser={
            "aggregated_probabilities": {
                "neutral": 0.1,
                "satisfied": 0.05,
                "frustrated": 0.1,
                "upset": 0.15,
                "distressed": 0.6,
            },
            "provider_confidence": 0.6,
            "fallback": False,
        },
        non_emotion={"vad": {"speech_ratio": 0.05}},
        prosody=ProsodyEvidence(active_ratio=0.05),
    )
    prosody = _neutral_prosody()
    noise, _, overlap, silence = _base_partials()
    quality_bad = QualityPartial(
        quality=AudioQuality.SEVERELY_IMPAIRED, reasons=["clipping"], confidence=0.5
    )
    result, _ = _engine().fuse(
        emotion=prosody,
        noise=noise,
        quality=quality_bad,
        overlap=overlap,
        silence=silence,
        evidence=evidence,
    )
    # Clear quality path for comparison
    quality_ok = QualityPartial(quality=AudioQuality.CLEAR, reasons=[], confidence=0.8)
    evidence_agree = InternalEvidence(
        transcript_text="thanks",
        linguistic_emotion={
            "probabilities": {
                "neutral": 0.1,
                "satisfied": 0.7,
                "frustrated": 0.1,
                "upset": 0.05,
                "distressed": 0.05,
            }
        },
        acoustic_ser={
            "aggregated_probabilities": {
                "neutral": 0.15,
                "satisfied": 0.65,
                "frustrated": 0.1,
                "upset": 0.05,
                "distressed": 0.05,
            },
            "provider_confidence": 0.75,
            "fallback": False,
        },
        non_emotion={"vad": {"speech_ratio": 0.6}},
        prosody=ProsodyEvidence(active_ratio=0.6),
    )
    result_ok, _ = _engine().fuse(
        emotion=EmotionPartial(
            tone=EmotionalTone.SATISFIED,
            intensity=EmotionalIntensity.MEDIUM,
            distribution={
                "neutral": 0.15,
                "satisfied": 0.65,
                "frustrated": 0.1,
                "upset": 0.05,
                "distressed": 0.05,
            },
            confidence=0.7,
        ),
        noise=noise,
        quality=quality_ok,
        overlap=overlap,
        silence=silence,
        evidence=evidence_agree,
    )
    assert result.confidence < result_ok.confidence


def test_confidence_rises_when_independent_evidence_agrees() -> None:
    evidence = InternalEvidence(
        transcript_text="I really appreciate your help",
        linguistic_emotion={
            "probabilities": {
                "neutral": 0.1,
                "satisfied": 0.75,
                "frustrated": 0.05,
                "upset": 0.05,
                "distressed": 0.05,
            }
        },
        acoustic_ser={
            "aggregated_probabilities": {
                "neutral": 0.12,
                "satisfied": 0.7,
                "frustrated": 0.08,
                "upset": 0.05,
                "distressed": 0.05,
            },
            "provider_confidence": 0.8,
            "fallback": False,
        },
        non_emotion={"vad": {"speech_ratio": 0.55}},
    )
    prosody = EmotionPartial(
        tone=EmotionalTone.SATISFIED,
        intensity=EmotionalIntensity.MEDIUM,
        distribution={
            "neutral": 0.2,
            "satisfied": 0.55,
            "frustrated": 0.1,
            "upset": 0.1,
            "distressed": 0.05,
        },
        confidence=0.5,
    )
    noise, quality, overlap, silence = _base_partials()
    result, updated = _engine().fuse(
        emotion=prosody,
        noise=noise,
        quality=quality,
        overlap=overlap,
        silence=silence,
        evidence=evidence,
    )
    assert result.emotional_tone is EmotionalTone.SATISFIED
    assert updated.fusion["agreement"] >= 0.67
    assert result.confidence >= 0.55


def test_component_failure_lowers_confidence() -> None:
    evidence = InternalEvidence(
        transcript_text="",
        linguistic_emotion={
            "probabilities": {
                "neutral": 0.2,
                "satisfied": 0.2,
                "frustrated": 0.2,
                "upset": 0.2,
                "distressed": 0.2,
            }
        },
        acoustic_ser={
            "aggregated_probabilities": {
                "neutral": 1.0,
                "satisfied": 0.0,
                "frustrated": 0.0,
                "upset": 0.0,
                "distressed": 0.0,
            },
            "provider_confidence": 0.2,
            "fallback": True,
        },
    )
    partial, trace = fuse_emotion(prosody=_neutral_prosody(), evidence=evidence)
    assert trace.failures >= 1
    noise, quality, overlap, silence = _base_partials()
    result, _ = _engine().fuse(
        emotion=partial,
        noise=noise,
        quality=quality,
        overlap=overlap,
        silence=silence,
        evidence=evidence,
    )
    assert result.confidence < 0.7


def test_segment_to_call_aggregation_keeps_positive() -> None:
    """Short clearly-positive window should influence call-level tone."""
    segments = [
        EmotionSegment(
            start_seconds=0.0,
            end_seconds=10.0,
            probabilities={
                "neutral": 0.82,
                "satisfied": 0.08,
                "frustrated": 0.05,
                "upset": 0.03,
                "distressed": 0.02,
            },
            score=0.82,
        ),
        EmotionSegment(
            start_seconds=10.0,
            end_seconds=11.2,
            probabilities={
                "neutral": 0.10,
                "satisfied": 0.72,
                "frustrated": 0.08,
                "upset": 0.05,
                "distressed": 0.05,
            },
            score=0.72,
        ),
    ]
    agg = aggregate_emotion_segments(segments, config=CalibrationConfig())
    assert agg.probabilities["satisfied"] > 0.18
    assert agg.segment_count == 2


def test_segment_to_call_aggregation_keeps_near_peak_positive() -> None:
    """Near-peak satisfied (not hard argmax) must survive long neutral averaging."""
    segments = [
        EmotionSegment(
            start_seconds=0.0,
            end_seconds=20.0,
            probabilities={
                "neutral": 0.82,
                "satisfied": 0.05,
                "frustrated": 0.05,
                "upset": 0.04,
                "distressed": 0.04,
            },
            score=0.82,
        ),
        EmotionSegment(
            start_seconds=20.0,
            end_seconds=21.0,
            probabilities={
                "neutral": 0.40,
                "satisfied": 0.32,
                "frustrated": 0.10,
                "upset": 0.10,
                "distressed": 0.08,
            },
            score=0.40,
        ),
    ]
    agg = aggregate_emotion_segments(segments, config=CalibrationConfig())
    assert agg.probabilities["satisfied"] > 0.10
    assert agg.segment_count == 2


def test_segment_to_call_aggregation_keeps_escalation() -> None:
    segments = [
        EmotionSegment(
            start_seconds=0.0,
            end_seconds=8.0,
            probabilities={
                "neutral": 0.8,
                "satisfied": 0.05,
                "frustrated": 0.1,
                "upset": 0.03,
                "distressed": 0.02,
            },
            score=0.8,
        ),
        EmotionSegment(
            start_seconds=8.0,
            end_seconds=9.5,
            probabilities={
                "neutral": 0.05,
                "satisfied": 0.02,
                "frustrated": 0.1,
                "upset": 0.2,
                "distressed": 0.63,
            },
            score=0.85,
        ),
    ]
    agg = aggregate_emotion_segments(segments, config=CalibrationConfig())
    assert agg.probabilities["distressed"] > agg.probabilities["neutral"] * 0.3
    assert agg.segment_count == 2


def test_strong_ser_upset_survives_mild_disagreement() -> None:
    """Customer SER peak must not be erased into neutral by soft gates."""
    votes = [
        ProviderVote(
            name="linguistic",
            distribution={
                "neutral": 0.54,
                "satisfied": 0.04,
                "frustrated": 0.09,
                "upset": 0.10,
                "distressed": 0.23,
            },
            reliability=0.22,
            available=True,
        ),
        ProviderVote(
            name="acoustic_ser",
            distribution={
                "neutral": 0.11,
                "satisfied": 0.05,
                "frustrated": 0.31,
                "upset": 0.44,
                "distressed": 0.09,
            },
            reliability=0.45,
            available=True,
        ),
        ProviderVote(
            name="prosody",
            distribution={
                "neutral": 0.75,
                "satisfied": 0.05,
                "frustrated": 0.10,
                "upset": 0.05,
                "distressed": 0.05,
            },
            reliability=0.10,
            available=True,
        ),
    ]
    partial, trace = fuse_emotion_votes(
        votes,
        config=CalibrationConfig(
            weights=EnsembleWeights(linguistic=0.25, acoustic_ser=0.55, prosody=0.20)
        ),
        prosody_activation=0.55,
        escalation=0.55,
    )
    assert partial.tone is EmotionalTone.UPSET
    assert partial.intensity is not EmotionalIntensity.LOW
    assert trace.escalation == 0.55


def test_intensity_not_low_from_tone_uncertainty_alone() -> None:
    """High escalation + agreement → medium/high even if tone margin is soft."""
    votes = [
        ProviderVote(
            name="acoustic_ser",
            distribution={
                "neutral": 0.15,
                "satisfied": 0.05,
                "frustrated": 0.25,
                "upset": 0.45,
                "distressed": 0.10,
            },
            reliability=0.5,
            available=True,
        ),
        ProviderVote(
            name="linguistic",
            distribution={
                "neutral": 0.20,
                "satisfied": 0.05,
                "frustrated": 0.25,
                "upset": 0.40,
                "distressed": 0.10,
            },
            reliability=0.35,
            available=True,
        ),
    ]
    partial, _ = fuse_emotion_votes(
        votes,
        config=CalibrationConfig(),
        prosody_activation=0.6,
        escalation=0.7,
    )
    assert partial.intensity in (EmotionalIntensity.MEDIUM, EmotionalIntensity.HIGH)
    assert partial.intensity is not EmotionalIntensity.LOW


def test_ensemble_weights_are_configurable() -> None:
    ling_heavy = CalibrationConfig(
        weights=EnsembleWeights(linguistic=0.8, acoustic_ser=0.1, prosody=0.1).normalized()
    )
    ser_heavy = CalibrationConfig(
        weights=EnsembleWeights(linguistic=0.1, acoustic_ser=0.8, prosody=0.1).normalized()
    )
    evidence = InternalEvidence(
        transcript_text="thank you",
        linguistic_emotion={
            "probabilities": {
                "neutral": 0.1,
                "satisfied": 0.8,
                "frustrated": 0.05,
                "upset": 0.03,
                "distressed": 0.02,
            }
        },
        acoustic_ser={
            "aggregated_probabilities": {
                "neutral": 0.1,
                "satisfied": 0.05,
                "frustrated": 0.7,
                "upset": 0.1,
                "distressed": 0.05,
            },
            "provider_confidence": 0.8,
            "fallback": False,
        },
    )
    p_ling, _ = fuse_emotion(prosody=_neutral_prosody(), evidence=evidence, config=ling_heavy)
    p_ser, _ = fuse_emotion(prosody=_neutral_prosody(), evidence=evidence, config=ser_heavy)
    assert p_ling.tone is EmotionalTone.SATISFIED
    assert p_ser.tone is EmotionalTone.FRUSTRATED


def test_baseline_provider_records_fusion_evidence(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "tone.wav", sine_wave(1.0), 16000)
    clip = load_audio_clip(path, settings=Settings(artifacts_dir=tmp_path, analysis_sample_rate=16000))
    result, evidence = BaselineV1Provider().analyze(clip, include_evidence=True)
    PredictionResult.model_validate(result.to_contract_dict())
    assert evidence is not None
    assert "fusion" in evidence.to_debug_dict()
    assert evidence.component_scores.get("loudness_used_for_tone") == 0.0


def test_evaluation_metrics_aggregate_only() -> None:
    expected = [
        PredictionResult(
            emotional_tone=EmotionalTone.SATISFIED,
            emotional_intensity=EmotionalIntensity.LOW,
            background_noise_present=False,
            background_noise_type="",
            background_noise_severity=BackgroundNoiseSeverity.NONE,
            audio_quality=AudioQuality.CLEAR,
            speaker_overlap_present=False,
            long_silence_present=False,
            confidence=0.7,
        ),
        PredictionResult(
            emotional_tone=EmotionalTone.FRUSTRATED,
            emotional_intensity=EmotionalIntensity.MEDIUM,
            background_noise_present=False,
            background_noise_type="",
            background_noise_severity=BackgroundNoiseSeverity.NONE,
            audio_quality=AudioQuality.CLEAR,
            speaker_overlap_present=False,
            long_silence_present=False,
            confidence=0.6,
        ),
    ]
    predicted = [
        expected[0].model_copy(update={"confidence": 0.8}),
        expected[1].model_copy(
            update={"emotional_tone": EmotionalTone.NEUTRAL, "confidence": 0.4}
        ),
    ]
    summary = evaluate_tone_predictions(expected, predicted)
    assert summary.n_examples == 2
    assert 0.0 <= summary.accuracy <= 1.0
    assert "filename" not in summary.to_dict()
    assert "labels" not in summary.to_dict() or isinstance(summary.confusion, dict)
