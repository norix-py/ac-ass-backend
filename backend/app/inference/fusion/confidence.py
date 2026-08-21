"""Overall confidence from agreement, quality, speech density, entropy, role, and failures."""

from __future__ import annotations

from app.domain.internals import (
    EmotionPartial,
    NoisePartial,
    OverlapPartial,
    QualityPartial,
    SilencePartial,
)
from app.domain.schema import AudioQuality
from app.inference.evidence import InternalEvidence
from app.inference.fusion.config import CalibrationConfig
from app.inference.fusion.distributions import entropy, peak_mass
from app.inference.fusion.emotion import EmotionFusionTrace


def compute_confidence(
    *,
    emotion: EmotionPartial,
    noise: NoisePartial,
    quality: QualityPartial,
    overlap: OverlapPartial,
    silence: SilencePartial,
    evidence: InternalEvidence,
    trace: EmotionFusionTrace,
    config: CalibrationConfig | None = None,
) -> float:
    """
    Confidence represents uncertainty in the complete result.

    Falls when semantic/acoustic providers disagree, speaker role is uncertain,
    audio is impaired, predictions are diffuse, or a provider failed.
    """
    cfg = config or CalibrationConfig()
    score = cfg.confidence_base

    # Agreement / disagreement across emotion providers
    score -= cfg.disagreement_penalty * trace.disagreement
    if trace.agreement >= 0.67 and len(trace.sources_used) >= 2:
        score += cfg.agreement_bonus * trace.agreement

    # Audio quality reliability
    q = quality.quality or AudioQuality.CLEAR
    if q is AudioQuality.SEVERELY_IMPAIRED:
        score -= cfg.quality_penalty_severe
    elif q is AudioQuality.SLIGHTLY_IMPAIRED:
        score -= cfg.quality_penalty_slight

    # Sparse speech
    speech_ratio = _speech_ratio(evidence)
    if speech_ratio < cfg.sparse_speech_ratio:
        score -= cfg.sparse_speech_penalty * (
            1.0 - speech_ratio / max(cfg.sparse_speech_ratio, 1e-6)
        )

    # Diffuse emotion distribution
    dist = emotion.distribution or {}
    h = entropy(dist) if dist else trace.entropy
    if h >= cfg.diffuse_entropy_threshold:
        score -= cfg.diffuse_penalty * min(
            1.0, (h - cfg.diffuse_entropy_threshold) / 0.5 + 0.5
        )
    else:
        score += 0.04 * peak_mass(dist)

    # Component failures
    score -= cfg.failure_penalty * float(trace.failures)

    # Speaker-role uncertainty
    speaker = evidence.speaker_analysis if isinstance(evidence.speaker_analysis, dict) else {}
    roles = speaker.get("roles") if isinstance(speaker, dict) else None
    if isinstance(roles, dict) and roles.get("uncertain"):
        role_conf = float(roles.get("role_confidence") or 0.0)
        score -= cfg.role_uncertainty_penalty * (1.0 - 0.5 * role_conf)

    # Blend in head-level confidences
    head_confs = [
        c
        for c in (
            emotion.confidence,
            noise.confidence,
            quality.confidence,
            overlap.confidence,
            silence.confidence,
        )
        if c is not None
    ]
    if head_confs:
        score = 0.60 * score + 0.40 * (sum(head_confs) / len(head_confs))

    # Prosody-only path stays conservative
    if len(trace.sources_used) <= 1 and "prosody" in trace.sources_used:
        score = min(score, cfg.prosody_only_confidence_cap)

    # Extra dampening when only one emotion source and disagreement undefined
    if len(trace.sources_used) == 1:
        score = min(score, 0.55)

    return float(max(cfg.confidence_floor, min(cfg.confidence_ceiling, score)))


def _speech_ratio(evidence: InternalEvidence) -> float:
    vad = (evidence.non_emotion or {}).get("vad") if evidence.non_emotion else None
    if isinstance(vad, dict) and "speech_ratio" in vad:
        return float(vad["speech_ratio"])
    if evidence.prosody.active_ratio > 0:
        return float(evidence.prosody.active_ratio)
    return float(max(0.0, 1.0 - evidence.silence_ratio))
