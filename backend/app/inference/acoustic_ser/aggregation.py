"""Segment-level emotion aggregation.

Goals:
- A short but strongly escalated section must not be erased by a long neutral section.
- A single noisy / tiny segment must not dominate the whole call.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.domain.schema import EmotionalTone
from app.inference.acoustic_ser.models import (
    AcousticSegmentEmotion,
    empty_tone_probs,
)


ESCALATION_TONES = (
    EmotionalTone.UPSET.value,
    EmotionalTone.DISTRESSED.value,
    EmotionalTone.FRUSTRATED.value,
)


@dataclass(frozen=True)
class AggregationConfig:
    duration_power: float = 0.7
    escalation_boost: float = 2.5
    escalation_threshold: float = 0.35
    max_segment_weight_fraction: float = 0.45
    min_segment_seconds: float = 0.25
    uncertainty_penalty: float = 0.5


def escalation_mass(probabilities: dict[str, float]) -> float:
    return float(
        probabilities.get(EmotionalTone.UPSET.value, 0.0)
        + probabilities.get(EmotionalTone.DISTRESSED.value, 0.0)
        + 0.5 * probabilities.get(EmotionalTone.FRUSTRATED.value, 0.0)
    )


def segment_weight(
    segment: AcousticSegmentEmotion,
    *,
    config: AggregationConfig,
) -> float:
    duration = max(0.0, segment.end_seconds - segment.start_seconds)
    if duration < config.min_segment_seconds:
        # Tiny segments get a hard floor then will be capped by max fraction —
        # prevents single noisy frames from owning the call after normalization.
        duration = config.min_segment_seconds * 0.5

    base = duration**config.duration_power
    esc = escalation_mass(segment.probabilities)
    boost = 1.0
    if esc >= config.escalation_threshold:
        # Emphasize strongly escalated windows without ignoring duration entirely.
        boost += config.escalation_boost * (esc - config.escalation_threshold)
    # Down-weight uncertain mappings / noisy predictions.
    certainty = max(0.15, 1.0 - config.uncertainty_penalty * segment.uncertainty)
    confidence = max(0.15, float(segment.score))
    return float(base * boost * certainty * confidence)


def aggregate_segments(
    segments: list[AcousticSegmentEmotion],
    *,
    config: AggregationConfig | None = None,
) -> tuple[dict[str, float], float, float, list[AcousticSegmentEmotion]]:
    """
    Returns (aggregated_probs, provider_confidence, uncertainty, weighted_segments).
    """
    config = config or AggregationConfig()
    if not segments:
        probs = empty_tone_probs()
        probs[EmotionalTone.NEUTRAL.value] = 1.0
        return probs, 0.2, 1.0, []

    raw_weights = [segment_weight(seg, config=config) for seg in segments]
    total_raw = sum(raw_weights) or 1.0
    # Cap any single segment's share so one noisy window cannot dominate.
    capped = []
    for w in raw_weights:
        frac = w / total_raw
        if frac > config.max_segment_weight_fraction:
            w = total_raw * config.max_segment_weight_fraction
        capped.append(w)
    total = sum(capped) or 1.0

    aggregated = empty_tone_probs()
    uncertainty = 0.0
    weighted_segments: list[AcousticSegmentEmotion] = []
    for seg, w in zip(segments, capped, strict=True):
        nw = w / total
        weighted_segments.append(seg.model_copy(update={"weight": nw}))
        for tone, p in seg.probabilities.items():
            if tone in aggregated:
                aggregated[tone] += nw * float(p)
        uncertainty += nw * float(seg.uncertainty)

    tsum = sum(aggregated.values()) or 1.0
    aggregated = {k: v / tsum for k, v in aggregated.items()}

    # Confidence: peaked distribution + low uncertainty + multi-segment agreement.
    peak = max(aggregated.values()) if aggregated else 0.0
    entropy_proxy = 1.0 - peak  # crude; lower peak → lower confidence
    agreement = _segment_agreement(segments, aggregated)
    confidence = float(
        max(
            0.05,
            min(
                0.95,
                0.55 * peak + 0.25 * agreement + 0.20 * (1.0 - uncertainty) - 0.15 * entropy_proxy,
            ),
        )
    )
    return aggregated, confidence, float(min(1.0, uncertainty)), weighted_segments


def _segment_agreement(
    segments: list[AcousticSegmentEmotion],
    aggregated: dict[str, float],
) -> float:
    if not segments:
        return 0.0
    top = max(aggregated, key=aggregated.get)
    matches = 0
    for seg in segments:
        if not seg.probabilities:
            continue
        seg_top = max(seg.probabilities, key=seg.probabilities.get)
        if seg_top == top:
            matches += 1
    return matches / len(segments)


def argmax_tone(probabilities: dict[str, float]) -> str:
    if not probabilities:
        return EmotionalTone.NEUTRAL.value
    return max(probabilities.items(), key=lambda kv: kv[1])[0]
