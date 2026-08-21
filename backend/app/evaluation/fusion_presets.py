"""Compare a small predeclared set of hybrid fusion weight presets.

Never searches hundreds of combinations. Never encodes filename-specific behavior.
Leave-one-group-out is a sanity check only — not proof of generalization.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from app.domain.internals import EmotionPartial
from app.domain.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    PredictionResult,
)
from app.evaluation.dataset import LabeledExample
from app.evaluation.grouping import leave_one_group_out
from app.evaluation.metrics import evaluate_tone_predictions
from app.inference.evidence import InternalEvidence
from app.inference.fusion import FUSION_WEIGHT_PRESETS, CalibrationConfig
from app.inference.fusion.emotion import fuse_emotion


def _tone_result_from_partial(
    partial: EmotionPartial,
    *,
    confidence: float,
) -> PredictionResult:
    """Minimal PredictionResult carrying tone/intensity for metric helpers."""
    return PredictionResult(
        emotional_tone=partial.tone or EmotionalTone.NEUTRAL,
        emotional_intensity=partial.intensity or EmotionalIntensity.LOW,
        background_noise_present=False,
        background_noise_type="",
        background_noise_severity=BackgroundNoiseSeverity.NONE,
        audio_quality=AudioQuality.CLEAR,
        speaker_overlap_present=False,
        long_silence_present=False,
        confidence=float(confidence),
    )


def compare_predeclared_fusion_presets(
    *,
    examples: list[LabeledExample],
    evidences: list[InternalEvidence],
    prosody_partials: list[EmotionPartial | None] | None = None,
    base_config: CalibrationConfig | None = None,
) -> dict[str, Any]:
    """
    Score the three predeclared presets by replaying emotion fusion on captured evidence.

    LOGO means are sanity checks only (n is tiny).
    """
    if len(examples) != len(evidences):
        raise ValueError("examples and evidences must align.")
    prosody_partials = prosody_partials or [None] * len(examples)
    if len(prosody_partials) != len(examples):
        raise ValueError("prosody_partials must align with examples.")

    base = base_config or CalibrationConfig()
    rows: list[dict[str, Any]] = []
    for name, weights in FUSION_WEIGHT_PRESETS.items():
        cfg = replace(base, weights=weights.normalized())
        preds: list[PredictionResult] = []
        distributions: list[dict[str, float]] = []
        for i, evidence in enumerate(evidences):
            partial, trace = fuse_emotion(
                prosody=prosody_partials[i],
                evidence=evidence,
                config=cfg,
            )
            conf = float(
                max(
                    0.05,
                    min(
                        0.92,
                        0.45 * (partial.confidence or 0.4)
                        + 0.25 * (1.0 - trace.disagreement)
                        + 0.20 * trace.agreement,
                    ),
                )
            )
            preds.append(_tone_result_from_partial(partial, confidence=conf))
            distributions.append(dict(partial.distribution or {}))

        expected = [ex.expected for ex in examples]
        tone = evaluate_tone_predictions(expected, preds)
        intensity_ok = sum(
            1
            for e, p in zip(expected, preds, strict=True)
            if e.emotional_intensity == p.emotional_intensity
        ) / max(len(expected), 1)

        group_ids = [ex.group_id for ex in examples]
        logo_acc: list[float] = []
        logo_f1: list[float] = []
        if len(set(group_ids)) >= 2:
            for fold in leave_one_group_out(group_ids):
                fold_exp = [expected[i] for i in fold.test_indices]
                fold_pred = [preds[i] for i in fold.test_indices]
                m = evaluate_tone_predictions(fold_exp, fold_pred)
                logo_acc.append(float(m.accuracy))
                logo_f1.append(float(m.macro_f1))

        rows.append(
            {
                "preset": name,
                "weights": weights.normalized().as_dict(),
                "tone_accuracy": float(tone.accuracy),
                "tone_macro_f1": float(tone.macro_f1),
                "intensity_accuracy": float(intensity_ok),
                "logo_mean_tone_accuracy": (
                    float(sum(logo_acc) / len(logo_acc)) if logo_acc else None
                ),
                "logo_mean_tone_macro_f1": (
                    float(sum(logo_f1) / len(logo_f1)) if logo_f1 else None
                ),
                "per_call": [
                    {
                        "filename": examples[i].filename,
                        "pred_tone": preds[i].emotional_tone.value,
                        "pred_intensity": preds[i].emotional_intensity.value,
                        "confidence": float(preds[i].confidence),
                        "probabilities": {
                            k: round(float(v), 4) for k, v in distributions[i].items()
                        },
                    }
                    for i in range(len(examples))
                ],
            }
        )

    return {
        "presets_compared": list(FUSION_WEIGHT_PRESETS.keys()),
        "note": (
            "Small predeclared set only. LOGO is a sanity check, not proof of "
            "generalization. No filename-specific configuration."
        ),
        "results": rows,
    }
