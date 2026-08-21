"""Explicit mapping from native classifier labels into the AutoAce emotion taxonomy.

This is calibration, not hard-coded final classification. Downstream fusion (later)
consumes probability-like evidence.
"""

from __future__ import annotations

from app.domain.schema import EmotionalTone
from app.inference.linguistic.models import LinguisticEmotionEvidence

# Semantic intent of the weights (illustrative — not keyword rules):
# appreciation/relief-like source labels tilt toward satisfied
# mild complaint/impatience-like labels toward frustrated
# strong anger/agitation toward upset
# panic/fear/sadness/overwhelm toward distressed
DEFAULT_LABEL_MAP: dict[str, dict[str, float]] = {
    # j-hartmann/emotion-english-distilroberta-base
    "joy": {
        EmotionalTone.SATISFIED.value: 0.85,
        EmotionalTone.NEUTRAL.value: 0.15,
    },
    "neutral": {
        EmotionalTone.NEUTRAL.value: 1.0,
    },
    "anger": {
        EmotionalTone.UPSET.value: 0.55,
        EmotionalTone.FRUSTRATED.value: 0.30,
        EmotionalTone.DISTRESSED.value: 0.10,
        EmotionalTone.NEUTRAL.value: 0.05,
    },
    "disgust": {
        EmotionalTone.FRUSTRATED.value: 0.45,
        EmotionalTone.UPSET.value: 0.35,
        EmotionalTone.NEUTRAL.value: 0.20,
    },
    "fear": {
        EmotionalTone.DISTRESSED.value: 0.70,
        EmotionalTone.UPSET.value: 0.15,
        EmotionalTone.NEUTRAL.value: 0.15,
    },
    "sadness": {
        EmotionalTone.DISTRESSED.value: 0.45,
        EmotionalTone.FRUSTRATED.value: 0.25,
        EmotionalTone.NEUTRAL.value: 0.30,
    },
    "surprise": {
        EmotionalTone.NEUTRAL.value: 0.55,
        EmotionalTone.FRUSTRATED.value: 0.20,
        EmotionalTone.SATISFIED.value: 0.15,
        EmotionalTone.UPSET.value: 0.10,
    },
    # Common sentiment labels (cardiffnlp / generic)
    "positive": {
        EmotionalTone.SATISFIED.value: 0.75,
        EmotionalTone.NEUTRAL.value: 0.25,
    },
    "negative": {
        EmotionalTone.FRUSTRATED.value: 0.40,
        EmotionalTone.UPSET.value: 0.30,
        EmotionalTone.DISTRESSED.value: 0.15,
        EmotionalTone.NEUTRAL.value: 0.15,
    },
    "label_0": {EmotionalTone.NEUTRAL.value: 1.0},  # often negative in some cards — remapped below
    "label_1": {EmotionalTone.NEUTRAL.value: 1.0},
    "label_2": {EmotionalTone.NEUTRAL.value: 1.0},
}

# CardiffNLP twitter-roberta-base-sentiment-latest style ids
CARDDIFF_SENTIMENT_MAP: dict[str, dict[str, float]] = {
    "negative": {
        EmotionalTone.FRUSTRATED.value: 0.40,
        EmotionalTone.UPSET.value: 0.30,
        EmotionalTone.DISTRESSED.value: 0.15,
        EmotionalTone.NEUTRAL.value: 0.15,
    },
    "neutral": {EmotionalTone.NEUTRAL.value: 1.0},
    "positive": {
        EmotionalTone.SATISFIED.value: 0.75,
        EmotionalTone.NEUTRAL.value: 0.25,
    },
}


def empty_tone_vector() -> dict[str, float]:
    return {tone.value: 0.0 for tone in EmotionalTone}


def map_source_scores(
    source_scores: dict[str, float],
    *,
    mapping: dict[str, dict[str, float]] | None = None,
    mapping_name: str = "default_label_map",
    source_model: str = "",
    text_used: str = "",
    latency_ms: float = 0.0,
) -> LinguisticEmotionEvidence:
    """Soft-map native class probabilities into the contract taxonomy."""
    table = mapping or DEFAULT_LABEL_MAP
    target = empty_tone_vector()
    total_source = sum(max(0.0, float(v)) for v in source_scores.values())
    if total_source <= 0:
        target[EmotionalTone.NEUTRAL.value] = 1.0
        return LinguisticEmotionEvidence(
            probabilities=target,
            source_scores=dict(source_scores),
            source_model=source_model,
            mapping_name=mapping_name,
            latency_ms=latency_ms,
            text_used=text_used,
        )

    for label, raw in source_scores.items():
        weight = max(0.0, float(raw)) / total_source
        key = label.strip().lower()
        row = table.get(key) or table.get(label) or {EmotionalTone.NEUTRAL.value: 1.0}
        row_total = sum(max(0.0, float(v)) for v in row.values()) or 1.0
        for tone, tone_w in row.items():
            if tone not in target:
                continue
            target[tone] += weight * (max(0.0, float(tone_w)) / row_total)

    evidence = LinguisticEmotionEvidence(
        probabilities=target,
        source_scores={k: float(v) for k, v in source_scores.items()},
        source_model=source_model,
        mapping_name=mapping_name,
        latency_ms=latency_ms,
        text_used=text_used,
    )
    return evidence.normalized()
