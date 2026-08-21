"""Conservative emotion baseline.

Deterministic acoustics alone do NOT reliably determine emotional tone.
Defaults to neutral unless relative prosody cues are meaningful.
Absolute loudness / peak / RMS are intentionally excluded as tone drivers.
"""

from __future__ import annotations

from app.audio.models import AudioClip
from app.domain.internals import EmotionPartial
from app.domain.schema import EmotionalIntensity, EmotionalTone
from app.inference.baseline_v1.thresholds import BaselineThresholds
from app.inference.evidence import InternalEvidence


class BaselineEmotionComponent:
    name = "baseline_v1_emotion"

    def __init__(self, thresholds: BaselineThresholds | None = None) -> None:
        self.thresholds = thresholds or BaselineThresholds()

    def predict(self, clip: AudioClip, evidence: InternalEvidence) -> EmotionPartial:
        thr = self.thresholds
        prosody = evidence.prosody

        # Relative dynamics only — never absolute loudness.
        # Guard: if almost no relative activity, stay neutral (avoid sparse-CV artifacts).
        if prosody.active_ratio < 0.04:
            evidence.component_scores["emotion_activation"] = 0.0
            evidence.component_scores["loudness_used_for_tone"] = 0.0
            return EmotionPartial(
                tone=EmotionalTone.NEUTRAL,
                intensity=EmotionalIntensity.LOW,
                distribution={
                    EmotionalTone.NEUTRAL.value: 0.8,
                    EmotionalTone.SATISFIED.value: 0.05,
                    EmotionalTone.FRUSTRATED.value: 0.05,
                    EmotionalTone.UPSET.value: 0.05,
                    EmotionalTone.DISTRESSED.value: 0.05,
                },
                confidence=0.45,
            )

        cues = [
            prosody.energy_cv >= thr.prosody_energy_cv_cue,
            prosody.pitch_proxy_cv >= thr.prosody_pitch_cv_cue,
            prosody.zcr_cv >= thr.prosody_zcr_cv_cue,
            prosody.speaking_rate_proxy >= thr.prosody_speaking_rate_cue,
        ]
        cue_count = sum(1 for c in cues if c)
        # Score in [0, 1] from relative cues + energy range (dB span), not peak level.
        range_term = min(1.0, max(0.0, prosody.energy_range_db / 25.0))
        score = min(1.0, 0.22 * cue_count + 0.25 * range_term + 0.15 * min(1.0, prosody.energy_cv))

        evidence.component_scores["emotion_activation"] = score
        evidence.component_scores["loudness_used_for_tone"] = 0.0

        if score >= thr.intensity_high_score:
            intensity = EmotionalIntensity.HIGH
        elif score >= thr.intensity_medium_score:
            intensity = EmotionalIntensity.MEDIUM
        else:
            intensity = EmotionalIntensity.LOW

        # Tone: stay neutral unless evidence is meaningful. Never emit distressed/upset
        # from acoustics-only baseline — that would overclaim.
        if score >= thr.tone_non_neutral_score and cue_count >= 2:
            # Weak, conservative non-neutral bucket only.
            tone = EmotionalTone.FRUSTRATED
            distribution = {
                EmotionalTone.NEUTRAL.value: 0.35,
                EmotionalTone.FRUSTRATED.value: 0.45,
                EmotionalTone.SATISFIED.value: 0.05,
                EmotionalTone.UPSET.value: 0.1,
                EmotionalTone.DISTRESSED.value: 0.05,
            }
            confidence = 0.4
        else:
            tone = EmotionalTone.NEUTRAL
            if intensity is EmotionalIntensity.HIGH:
                intensity = EmotionalIntensity.MEDIUM
            distribution = {
                EmotionalTone.NEUTRAL.value: 0.75,
                EmotionalTone.SATISFIED.value: 0.05,
                EmotionalTone.FRUSTRATED.value: 0.1,
                EmotionalTone.UPSET.value: 0.05,
                EmotionalTone.DISTRESSED.value: 0.05,
            }
            confidence = 0.55 if score < thr.intensity_medium_score else 0.45

        return EmotionPartial(
            tone=tone,
            intensity=intensity,
            distribution=distribution,
            confidence=confidence,
        )
