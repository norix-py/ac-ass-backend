"""Segment → call aggregation for emotion distributions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.domain.schema import EmotionalTone
from app.inference.fusion.config import CalibrationConfig
from app.inference.fusion.distributions import (
    argmax_tone,
    empty_distribution,
    escalation_mass,
    normalize,
    peak_mass,
    positive_mass,
)


@dataclass(frozen=True)
class EmotionSegment:
    """Generic timed emotion evidence (SER, linguistic window, etc.)."""

    start_seconds: float
    end_seconds: float
    probabilities: Mapping[str, float]
    score: float = 0.0
    uncertainty: float = 0.0


@dataclass(frozen=True)
class CallAggregationResult:
    probabilities: dict[str, float]
    confidence: float
    uncertainty: float
    segment_count: int
    top_tone: str


def aggregate_emotion_segments(
    segments: Sequence[EmotionSegment],
    *,
    config: CalibrationConfig | None = None,
) -> CallAggregationResult:
    """
    Aggregate timed emotion windows into a call-level distribution.

    Short escalated windows keep influence; a single noisy window cannot dominate.
    """
    cfg = config or CalibrationConfig()
    if not segments:
        probs = empty_distribution()
        probs[EmotionalTone.NEUTRAL.value] = 1.0
        return CallAggregationResult(
            probabilities=probs,
            confidence=0.2,
            uncertainty=1.0,
            segment_count=0,
            top_tone=EmotionalTone.NEUTRAL.value,
        )

    raw_weights: list[float] = []
    max_positive = 0.0
    for seg in segments:
        duration = max(0.0, float(seg.end_seconds) - float(seg.start_seconds))
        if duration < cfg.segment_min_seconds:
            duration = cfg.segment_min_seconds * 0.5
        base = duration**cfg.segment_duration_power
        esc = escalation_mass(seg.probabilities)
        pos = positive_mass(seg.probabilities)
        max_positive = max(max_positive, pos)
        top = argmax_tone(seg.probabilities)
        peak = peak_mass(seg.probabilities)
        boost = 1.0
        # Short escalated *or* clearly positive windows keep influence;
        # duration alone must not wash them out on long calls.
        if esc >= cfg.segment_escalation_threshold:
            boost += cfg.segment_escalation_boost * (esc - cfg.segment_escalation_threshold)
        # Positive: argmax satisfied, or near-peak satisfied mass (neutral often
        # wins by a thin margin on polite telephony text). Cap via max-weight.
        clearly_positive = pos >= cfg.segment_positive_threshold and (
            top == EmotionalTone.SATISFIED.value
            or pos >= cfg.segment_positive_near_peak_ratio * max(peak, 1e-6)
        )
        if clearly_positive:
            boost += cfg.segment_positive_boost * (pos - cfg.segment_positive_threshold)
        certainty = max(0.15, 1.0 - 0.5 * float(seg.uncertainty))
        confidence = max(0.15, float(seg.score) if seg.score > 0 else peak)
        raw_weights.append(float(base * boost * certainty * confidence))

    total_raw = sum(raw_weights) or 1.0
    capped: list[float] = []
    for w in raw_weights:
        frac = w / total_raw
        if frac > cfg.segment_max_weight_fraction:
            w = total_raw * cfg.segment_max_weight_fraction
        capped.append(w)
    total = sum(capped) or 1.0

    aggregated = empty_distribution()
    uncertainty = 0.0
    for seg, w in zip(segments, capped, strict=True):
        nw = w / total
        normed = normalize(seg.probabilities)
        for tone, p in normed.items():
            aggregated[tone] += nw * p
        uncertainty += nw * float(seg.uncertainty)

    aggregated = normalize(aggregated)
    # Robust positive max-pool blend: short clear positives influence call tone
    # without letting a single noisy sentence rewrite the distribution.
    blend = float(getattr(cfg, "segment_positive_maxpool_blend", 0.0) or 0.0)
    if blend > 0.0 and max_positive >= cfg.segment_positive_threshold:
        sat = EmotionalTone.SATISFIED.value
        pooled = min(0.55, max_positive)
        alpha = blend * (pooled - cfg.segment_positive_threshold) / max(
            1e-6, 0.55 - cfg.segment_positive_threshold
        )
        alpha = float(max(0.0, min(blend, alpha)))
        for tone in list(aggregated.keys()):
            if tone == sat:
                aggregated[tone] = (1.0 - alpha) * aggregated[tone] + alpha * pooled
            else:
                aggregated[tone] *= 1.0 - alpha
        aggregated = normalize(aggregated)
    peak = peak_mass(aggregated)
    tops = [argmax_tone(seg.probabilities) for seg in segments]
    mode = max(set(tops), key=tops.count) if tops else EmotionalTone.NEUTRAL.value
    agreement = tops.count(mode) / len(tops) if tops else 0.0
    confidence = float(
        max(
            0.05,
            min(
                0.95,
                0.55 * peak + 0.25 * agreement + 0.20 * (1.0 - min(1.0, uncertainty)),
            ),
        )
    )
    return CallAggregationResult(
        probabilities=aggregated,
        confidence=confidence,
        uncertainty=float(min(1.0, uncertainty)),
        segment_count=len(segments),
        top_tone=argmax_tone(aggregated),
    )
