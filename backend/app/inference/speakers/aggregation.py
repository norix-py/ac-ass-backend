"""Aggregate emotion evidence primarily over CUSTOMER speaker segments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from app.domain.schema import EmotionalIntensity, EmotionalTone
from app.inference.speakers.models import (
    RoleAssignment,
    SpeakerSegment,
    empty_tone_probs,
)


ESCALATION = (
    EmotionalTone.UPSET.value,
    EmotionalTone.DISTRESSED.value,
    EmotionalTone.FRUSTRATED.value,
)


@dataclass(frozen=True)
class CustomerAggregationConfig:
    duration_power: float = 0.7
    escalation_boost: float = 2.5
    escalation_threshold: float = 0.35
    max_segment_weight_fraction: float = 0.45
    min_segment_seconds: float = 0.25
    role_uncertainty_confidence_factor: float = 0.65  # multiply when roles.uncertain


def _normalize(probs: Mapping[str, float]) -> dict[str, float]:
    out = empty_tone_probs()
    for k in out:
        out[k] = max(0.0, float(probs.get(k, 0.0)))
    total = sum(out.values())
    if total <= 0:
        out[EmotionalTone.NEUTRAL.value] = 1.0
        return out
    return {k: v / total for k, v in out.items()}


def _segment_weight(duration: float, probs: Mapping[str, float], *, config: CustomerAggregationConfig) -> float:
    dur = max(config.min_segment_seconds * 0.5, duration)
    if duration < config.min_segment_seconds:
        dur = config.min_segment_seconds * 0.5
    base = dur**config.duration_power
    esc = (
        float(probs.get(EmotionalTone.UPSET.value, 0.0))
        + float(probs.get(EmotionalTone.DISTRESSED.value, 0.0))
        + 0.5 * float(probs.get(EmotionalTone.FRUSTRATED.value, 0.0))
    )
    boost = 1.0
    if esc >= config.escalation_threshold:
        boost += config.escalation_boost * (esc - config.escalation_threshold)
    peak = max((float(v) for v in probs.values()), default=0.15)
    return float(base * boost * max(0.15, peak))


def aggregate_role_emotion(
    segments: list[SpeakerSegment],
    *,
    speaker_id: str | None,
    config: CustomerAggregationConfig | None = None,
) -> dict[str, Any]:
    cfg = config or CustomerAggregationConfig()
    if not speaker_id:
        probs = empty_tone_probs()
        probs[EmotionalTone.NEUTRAL.value] = 1.0
        return {
            "speaker_id": None,
            "probabilities": probs,
            "intensity": EmotionalIntensity.LOW.value,
            "n_segments": 0,
            "speech_seconds": 0.0,
            "available": False,
        }

    chosen = [s for s in segments if s.speaker_id == speaker_id]
    weighted: list[tuple[float, dict[str, float]]] = []
    speech = 0.0
    for seg in chosen:
        speech += seg.duration
        probs = seg.emotion_evidence.get("probabilities") if seg.emotion_evidence else None
        if not isinstance(probs, Mapping) or not probs:
            # Prosody-neutral placeholder when segment lacks emotion yet.
            probs = empty_tone_probs()
            probs[EmotionalTone.NEUTRAL.value] = 1.0
        probs_n = _normalize(probs)
        w = _segment_weight(seg.duration, probs_n, config=cfg)
        weighted.append((w, probs_n))

    if not weighted:
        probs = empty_tone_probs()
        probs[EmotionalTone.NEUTRAL.value] = 1.0
        return {
            "speaker_id": speaker_id,
            "probabilities": probs,
            "intensity": EmotionalIntensity.LOW.value,
            "n_segments": 0,
            "speech_seconds": 0.0,
            "available": False,
        }

    raw_w = np.asarray([w for w, _ in weighted], dtype=np.float64)
    cap = cfg.max_segment_weight_fraction * float(raw_w.sum())
    raw_w = np.minimum(raw_w, cap)
    raw_w = raw_w / max(float(raw_w.sum()), 1e-12)

    mixed = empty_tone_probs()
    for w, probs in zip(raw_w.tolist(), (p for _, p in weighted), strict=True):
        for tone in mixed:
            mixed[tone] += float(w) * float(probs.get(tone, 0.0))
    mixed = _normalize(mixed)
    peak = max(mixed.values()) if mixed else 0.0
    non_neu = 1.0 - mixed.get(EmotionalTone.NEUTRAL.value, 0.0)
    if non_neu >= 0.55 and peak >= 0.4:
        intensity = EmotionalIntensity.HIGH.value
    elif non_neu >= 0.3:
        intensity = EmotionalIntensity.MEDIUM.value
    else:
        intensity = EmotionalIntensity.LOW.value

    return {
        "speaker_id": speaker_id,
        "probabilities": mixed,
        "intensity": intensity,
        "n_segments": len(chosen),
        "speech_seconds": round(speech, 3),
        "available": True,
        "weights": [round(float(w), 4) for w in raw_w.tolist()],
    }


def attach_segment_emotion_from_clip_distribution(
    segments: list[SpeakerSegment],
    clip_probs: Mapping[str, float],
    *,
    active_speaker_id: str | None = None,
) -> list[SpeakerSegment]:
    """
    Broadcast clip-level emotion onto segments (temporary until per-segment heads run).

    Prefer marking only the active speaker's segments when known; otherwise all.
    """
    probs = _normalize(clip_probs)
    out: list[SpeakerSegment] = []
    for seg in segments:
        if active_speaker_id is not None and seg.speaker_id != active_speaker_id:
            out.append(seg)
            continue
        out.append(
            seg.model_copy(
                update={
                    "emotion_evidence": {
                        **dict(seg.emotion_evidence or {}),
                        "probabilities": probs,
                        "source": "clip_level_broadcast",
                    }
                }
            )
        )
    return out


def apply_role_uncertainty_to_confidence(
    confidence: float,
    roles: RoleAssignment,
    *,
    config: CustomerAggregationConfig | None = None,
) -> float:
    cfg = config or CustomerAggregationConfig()
    c = float(confidence)
    if roles.uncertain or roles.role_confidence < 0.55:
        c *= cfg.role_uncertainty_confidence_factor
        c *= max(0.35, float(roles.role_confidence) + 0.35)
    return float(max(0.0, min(1.0, c)))
