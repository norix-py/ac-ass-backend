"""Metamorphic invariance rules — no trial-file expected labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from app.domain.schema import AudioQuality, EmotionalTone, PredictionResult


NEG_ESCALATION = {
    EmotionalTone.UPSET.value,
    EmotionalTone.DISTRESSED.value,
    EmotionalTone.FRUSTRATED.value,
}


@dataclass(frozen=True)
class InvarianceRule:
    rule_id: str
    description: str
    check: Callable[[PredictionResult, PredictionResult | None, dict[str, Any]], list[str]]


def _tone(p: PredictionResult) -> str:
    return p.emotional_tone.value if hasattr(p.emotional_tone, "value") else str(p.emotional_tone)


def _intensity(p: PredictionResult) -> str:
    return (
        p.emotional_intensity.value
        if hasattr(p.emotional_intensity, "value")
        else str(p.emotional_intensity)
    )


def _quality(p: PredictionResult) -> str:
    return p.audio_quality.value if hasattr(p.audio_quality, "value") else str(p.audio_quality)


def check_volume_does_not_invent_escalation(
    variant: PredictionResult,
    base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    """Changing volume alone should not change neutral → upset/frustrated/distressed."""
    if base is None:
        return ["missing_base"]
    base_tone = _tone(base)
    var_tone = _tone(variant)
    if base_tone == EmotionalTone.NEUTRAL.value and var_tone in NEG_ESCALATION:
        return [
            f"volume_invented_escalation: base={base_tone} → variant={var_tone}"
        ]
    if base_tone == EmotionalTone.SATISFIED.value and var_tone in {
        EmotionalTone.UPSET.value,
        EmotionalTone.DISTRESSED.value,
    }:
        return [
            f"volume_invented_escalation: base={base_tone} → variant={var_tone}"
        ]
    return []


def check_codec_does_not_invent_noise(
    variant: PredictionResult,
    base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    if base is None:
        return ["missing_base"]
    if (not base.background_noise_present) and variant.background_noise_present:
        return ["codec_invented_background_noise"]
    return []


def check_telephony_not_severe_impairment(
    variant: PredictionResult,
    _base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    if _quality(variant) == AudioQuality.SEVERELY_IMPAIRED.value:
        return ["telephony_bandwidth_marked_severely_impaired"]
    return []


def check_added_noise_affects_noise_not_auto_distress(
    variant: PredictionResult,
    base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    failures: list[str] = []
    if not variant.background_noise_present:
        failures.append("added_noise_did_not_set_background_noise_present")
    if base is not None:
        base_tone = _tone(base)
        var_tone = _tone(variant)
        # Adding noise alone should not invent distressed from a non-escalated base.
        if (
            base_tone not in NEG_ESCALATION
            and var_tone == EmotionalTone.DISTRESSED.value
        ):
            failures.append(
                f"added_noise_invented_distress: base={base_tone} → variant={var_tone}"
            )
    return failures


def check_dead_air_silence_not_distress(
    variant: PredictionResult,
    _base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    failures: list[str] = []
    if not variant.long_silence_present:
        failures.append("dead_air_did_not_set_long_silence")
    if _tone(variant) == EmotionalTone.DISTRESSED.value:
        failures.append("dead_air_invented_emotional_distress")
    return failures


def check_conversational_pauses_not_long_silence(
    variant: PredictionResult,
    _base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    if variant.long_silence_present:
        return ["ordinary_conversational_pauses_flagged_as_long_silence"]
    return []


def check_resample_tone_stability(
    variant: PredictionResult,
    base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    """Sample-rate change alone should not invent strong escalation."""
    if base is None:
        return ["missing_base"]
    if _tone(base) == EmotionalTone.NEUTRAL.value and _tone(variant) in {
        EmotionalTone.UPSET.value,
        EmotionalTone.DISTRESSED.value,
    }:
        return [
            f"resample_invented_escalation: {_tone(base)} → {_tone(variant)}"
        ]
    return []


def check_stereo_mono_no_noise_invention(
    variant: PredictionResult,
    base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    if base is None:
        return ["missing_base"]
    if (not base.background_noise_present) and variant.background_noise_present:
        return ["channel_layout_invented_background_noise"]
    return []


def check_dropouts_not_distress(
    variant: PredictionResult,
    base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    if base is None:
        return []
    if (
        _tone(base) not in NEG_ESCALATION
        and _tone(variant) == EmotionalTone.DISTRESSED.value
    ):
        return ["short_dropouts_invented_distress"]
    return []


def check_overlap_preferred(
    variant: PredictionResult,
    _base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    # Soft preference: document if missed; treat as warning-level via ctx.
    if not variant.speaker_overlap_present:
        return ["speaker_overlap_not_detected"]
    return []


def check_mild_clip_quality_signal(
    variant: PredictionResult,
    base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    """Mild clipping may impair quality; must not invent background noise from clean base."""
    failures: list[str] = []
    if base is not None and (not base.background_noise_present) and variant.background_noise_present:
        failures.append("mild_clipping_invented_background_noise")
    return failures


def check_compression_no_distress(
    variant: PredictionResult,
    base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    if base is None:
        return []
    if (
        _tone(base) not in NEG_ESCALATION
        and _tone(variant) == EmotionalTone.DISTRESSED.value
    ):
        return ["compression_artifacts_invented_distress"]
    return []


def check_boundary_burst_no_distress(
    variant: PredictionResult,
    base: PredictionResult | None,
    _ctx: dict[str, Any],
) -> list[str]:
    if base is None:
        return []
    if (
        _tone(base) not in NEG_ESCALATION
        and _tone(variant) == EmotionalTone.DISTRESSED.value
    ):
        return ["boundary_burst_invented_distress"]
    return []


INVARIANCE_RULES: dict[str, InvarianceRule] = {
    "volume_no_escalation": InvarianceRule(
        "volume_no_escalation",
        "Volume change alone must not turn neutral into frustrated/upset/distressed.",
        check_volume_does_not_invent_escalation,
    ),
    "codec_no_noise": InvarianceRule(
        "codec_no_noise",
        "Codec conversion alone must not invent background noise.",
        check_codec_does_not_invent_noise,
    ),
    "telephony_not_severe": InvarianceRule(
        "telephony_not_severe",
        "Ordinary telephony bandwidth alone must not cause severe impairment.",
        check_telephony_not_severe_impairment,
    ),
    "noise_fields_not_auto_distress": InvarianceRule(
        "noise_fields_not_auto_distress",
        "Added background noise should affect noise fields without inventing distress.",
        check_added_noise_affects_noise_not_auto_distress,
    ),
    "dead_air_silence_not_distress": InvarianceRule(
        "dead_air_silence_not_distress",
        "Dead air should set long_silence without inventing distress.",
        check_dead_air_silence_not_distress,
    ),
    "pauses_not_long_silence": InvarianceRule(
        "pauses_not_long_silence",
        "Ordinary conversational pauses must not be long silence.",
        check_conversational_pauses_not_long_silence,
    ),
    "resample_tone_stability": InvarianceRule(
        "resample_tone_stability",
        "Sample-rate change alone must not invent upset/distressed from neutral.",
        check_resample_tone_stability,
    ),
    "channel_no_noise": InvarianceRule(
        "channel_no_noise",
        "Mono/stereo layout alone must not invent background noise.",
        check_stereo_mono_no_noise_invention,
    ),
    "dropouts_no_distress": InvarianceRule(
        "dropouts_no_distress",
        "Short dropouts must not invent distressed.",
        check_dropouts_not_distress,
    ),
    "overlap_detected": InvarianceRule(
        "overlap_detected",
        "Synthetic speaker overlap should set speaker_overlap_present.",
        check_overlap_preferred,
    ),
    "mild_clip_no_noise": InvarianceRule(
        "mild_clip_no_noise",
        "Mild clipping must not invent background noise from a clean base.",
        check_mild_clip_quality_signal,
    ),
    "compression_no_distress": InvarianceRule(
        "compression_no_distress",
        "Compression artifacts must not invent distressed.",
        check_compression_no_distress,
    ),
    "boundary_burst_no_distress": InvarianceRule(
        "boundary_burst_no_distress",
        "Short emotional burst near a segment boundary must not invent distressed.",
        check_boundary_burst_no_distress,
    ),
}


def tone_stable(a: PredictionResult, b: PredictionResult) -> bool:
    return _tone(a) == _tone(b)


def prediction_fingerprint(p: PredictionResult) -> dict[str, Any]:
    return {
        "emotional_tone": _tone(p),
        "emotional_intensity": _intensity(p),
        "background_noise_present": bool(p.background_noise_present),
        "background_noise_type": p.background_noise_type,
        "background_noise_severity": (
            p.background_noise_severity.value
            if hasattr(p.background_noise_severity, "value")
            else str(p.background_noise_severity)
        ),
        "audio_quality": _quality(p),
        "speaker_overlap_present": bool(p.speaker_overlap_present),
        "long_silence_present": bool(p.long_silence_present),
        "confidence": float(p.confidence),
    }
