"""Central fusion engine: emotion + non-emotion partials → PredictionResult."""

from __future__ import annotations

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
from app.inference.evidence import InternalEvidence
from app.inference.fusion.confidence import compute_confidence
from app.inference.fusion.config import CalibrationConfig
from app.inference.fusion.emotion import fuse_emotion, trace_to_debug


class FusionEngine:
    """
    Deterministic fusion layer (not an LLM).

    Emotion combines semantic, acoustic SER, and prosody evidence with
    configurable ensemble weights. Non-emotion heads stay independent:
    poor quality never invents background noise; loudness never drives tone.
    """

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()

    def fuse(
        self,
        *,
        emotion: EmotionPartial | None,
        noise: NoisePartial,
        quality: QualityPartial,
        overlap: OverlapPartial,
        silence: SilencePartial,
        evidence: InternalEvidence,
    ) -> tuple[PredictionResult, InternalEvidence]:
        fused_emotion, trace = fuse_emotion(
            prosody=emotion,
            evidence=evidence,
            config=self.config,
        )

        # Non-emotion: schema invariants only — quality never invents noise.
        present, noise_type, severity = normalize_noise(noise)

        confidence = compute_confidence(
            emotion=fused_emotion,
            noise=noise,
            quality=quality,
            overlap=overlap,
            silence=silence,
            evidence=evidence,
            trace=trace,
            config=self.config,
        )

        scores = dict(evidence.component_scores)
        scores["overall_confidence"] = confidence
        scores["loudness_used_for_tone"] = 0.0
        scores["fusion_disagreement"] = float(trace.disagreement)
        scores["fusion_agreement"] = float(trace.agreement)
        scores["fusion_entropy"] = float(trace.entropy)

        result = PredictionResult(
            emotional_tone=fused_emotion.tone or EmotionalTone.NEUTRAL,
            emotional_intensity=fused_emotion.intensity or EmotionalIntensity.LOW,
            background_noise_present=present,
            background_noise_type=noise_type,
            background_noise_severity=severity,
            audio_quality=quality.quality or AudioQuality.CLEAR,
            speaker_overlap_present=bool(overlap.present),
            long_silence_present=bool(silence.present),
            confidence=confidence,
        )

        updated = evidence.model_copy(
            update={
                "component_scores": scores,
                "fusion": trace_to_debug(trace),
            }
        )
        return result, updated


def normalize_noise(noise: NoisePartial) -> tuple[bool, str, BackgroundNoiseSeverity]:
    """Enforce noise type/severity invariants. Does not consult audio quality."""
    present = bool(noise.present)
    severity = noise.severity or BackgroundNoiseSeverity.NONE
    noise_type = noise.noise_type if present else ""
    if not present:
        return False, "", BackgroundNoiseSeverity.NONE
    if severity is BackgroundNoiseSeverity.NONE:
        severity = BackgroundNoiseSeverity.LOW
    if not noise_type:
        noise_type = "unspecified background noise"
    return True, noise_type, severity


def fuse_partials(
    *,
    emotion: EmotionPartial,
    noise: NoisePartial,
    quality: QualityPartial,
    overlap: OverlapPartial,
    silence: SilencePartial,
    evidence: InternalEvidence,
    config: CalibrationConfig | None = None,
) -> PredictionResult:
    """
    Backward-compatible entry point.

    Mutates evidence in place with fusion scores/trace when possible; returns
    the public PredictionResult only (legacy callers ignore the evidence update).
    """
    engine = FusionEngine(config)
    result, updated = engine.fuse(
        emotion=emotion,
        noise=noise,
        quality=quality,
        overlap=overlap,
        silence=silence,
        evidence=evidence,
    )
    # Best-effort in-place update for mutable-style callers.
    evidence.component_scores = updated.component_scores
    evidence.fusion = updated.fusion
    return result
