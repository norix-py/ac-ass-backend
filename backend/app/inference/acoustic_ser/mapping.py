"""Configurable soft mapping from native SER labels → AutoAce taxonomy.

Ambiguous native classes intentionally spread mass and contribute uncertainty
rather than pretending a perfect one-to-one map.
"""

from __future__ import annotations

from app.domain.schema import EmotionalTone
from app.inference.acoustic_ser.models import empty_tone_probs

# Each native label → (tone weights, uncertainty mass in [0, 1])
# uncertainty_mass is how much we distrust a sharp assignment for that class.
MappingRow = tuple[dict[str, float], float]

SUPERB_ER_MAP: dict[str, MappingRow] = {
    "neu": ({EmotionalTone.NEUTRAL.value: 1.0}, 0.05),
    "neutral": ({EmotionalTone.NEUTRAL.value: 1.0}, 0.05),
    "hap": (
        {
            EmotionalTone.SATISFIED.value: 0.75,
            EmotionalTone.NEUTRAL.value: 0.25,
        },
        0.20,
    ),
    "happy": (
        {
            EmotionalTone.SATISFIED.value: 0.75,
            EmotionalTone.NEUTRAL.value: 0.25,
        },
        0.20,
    ),
    "ang": (
        {
            EmotionalTone.UPSET.value: 0.50,
            EmotionalTone.FRUSTRATED.value: 0.35,
            EmotionalTone.DISTRESSED.value: 0.10,
            EmotionalTone.NEUTRAL.value: 0.05,
        },
        0.35,  # anger ≠ uniquely upset vs frustrated
    ),
    "angry": (
        {
            EmotionalTone.UPSET.value: 0.50,
            EmotionalTone.FRUSTRATED.value: 0.35,
            EmotionalTone.DISTRESSED.value: 0.10,
            EmotionalTone.NEUTRAL.value: 0.05,
        },
        0.35,
    ),
    "sad": (
        {
            EmotionalTone.DISTRESSED.value: 0.40,
            EmotionalTone.NEUTRAL.value: 0.35,
            EmotionalTone.FRUSTRATED.value: 0.25,
        },
        0.45,  # sadness is a weak proxy for distressed on calls
    ),
    "sadness": (
        {
            EmotionalTone.DISTRESSED.value: 0.40,
            EmotionalTone.NEUTRAL.value: 0.35,
            EmotionalTone.FRUSTRATED.value: 0.25,
        },
        0.45,
    ),
}

# Richer 8-class RAVDESS-style taxonomy (optional large model)
RAVDESS_LIKE_MAP: dict[str, MappingRow] = {
    "neutral": ({EmotionalTone.NEUTRAL.value: 1.0}, 0.05),
    "calm": (
        {
            EmotionalTone.NEUTRAL.value: 0.70,
            EmotionalTone.SATISFIED.value: 0.30,
        },
        0.40,  # calm ≠ satisfied reliably
    ),
    "happy": (
        {
            EmotionalTone.SATISFIED.value: 0.80,
            EmotionalTone.NEUTRAL.value: 0.20,
        },
        0.20,
    ),
    "sad": (
        {
            EmotionalTone.DISTRESSED.value: 0.40,
            EmotionalTone.NEUTRAL.value: 0.35,
            EmotionalTone.FRUSTRATED.value: 0.25,
        },
        0.45,
    ),
    "angry": (
        {
            EmotionalTone.UPSET.value: 0.55,
            EmotionalTone.FRUSTRATED.value: 0.30,
            EmotionalTone.DISTRESSED.value: 0.10,
            EmotionalTone.NEUTRAL.value: 0.05,
        },
        0.30,
    ),
    "fearful": (
        {
            EmotionalTone.DISTRESSED.value: 0.65,
            EmotionalTone.UPSET.value: 0.20,
            EmotionalTone.NEUTRAL.value: 0.15,
        },
        0.35,
    ),
    "disgust": (
        {
            EmotionalTone.FRUSTRATED.value: 0.45,
            EmotionalTone.UPSET.value: 0.30,
            EmotionalTone.NEUTRAL.value: 0.25,
        },
        0.40,
    ),
    "surprised": (
        {
            EmotionalTone.NEUTRAL.value: 0.50,
            EmotionalTone.FRUSTRATED.value: 0.20,
            EmotionalTone.SATISFIED.value: 0.15,
            EmotionalTone.UPSET.value: 0.15,
        },
        0.55,  # highly ambiguous for call-center tone
    ),
}

MAPPING_PRESETS: dict[str, dict[str, MappingRow]] = {
    "superb_er": SUPERB_ER_MAP,
    "ravdess_like": RAVDESS_LIKE_MAP,
}


def normalize_label(label: str) -> str:
    return label.strip().lower().replace(" ", "_")


def map_native_scores(
    native_scores: dict[str, float],
    *,
    preset: str = "superb_er",
) -> tuple[dict[str, float], float, str | None]:
    """
    Soft-map native probabilities into AutoAce tones.

    Returns (mapped_probs, uncertainty, native_top_label).
    """
    table = MAPPING_PRESETS.get(preset) or SUPERB_ER_MAP
    target = empty_tone_probs()
    total = sum(max(0.0, float(v)) for v in native_scores.values())
    if total <= 0:
        target[EmotionalTone.NEUTRAL.value] = 1.0
        return target, 1.0, None

    uncertainty = 0.0
    top_label = max(native_scores.items(), key=lambda kv: float(kv[1]))[0]

    for label, raw in native_scores.items():
        weight = max(0.0, float(raw)) / total
        key = normalize_label(label)
        row = table.get(key)
        if row is None:
            # Unknown native class → dump to neutral with high uncertainty
            target[EmotionalTone.NEUTRAL.value] += weight
            uncertainty += weight * 0.8
            continue
        tone_weights, unc = row
        row_total = sum(max(0.0, float(v)) for v in tone_weights.values()) or 1.0
        for tone, tone_w in tone_weights.items():
            if tone in target:
                target[tone] += weight * (max(0.0, float(tone_w)) / row_total)
        uncertainty += weight * float(unc)

    tsum = sum(target.values()) or 1.0
    target = {k: v / tsum for k, v in target.items()}
    uncertainty = float(min(1.0, max(0.0, uncertainty)))
    return target, uncertainty, normalize_label(top_label)
