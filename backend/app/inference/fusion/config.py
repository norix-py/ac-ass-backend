"""Fusion / calibration configuration. Ensemble weights are tunable; never hard-code call outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


TONE_ORDER: tuple[str, ...] = (
    "neutral",
    "satisfied",
    "frustrated",
    "upset",
    "distressed",
)


@dataclass(frozen=True)
class EnsembleWeights:
    """Relative influence of independent emotion evidence sources."""

    linguistic: float = 0.30
    acoustic_ser: float = 0.50
    prosody: float = 0.20

    def normalized(self) -> EnsembleWeights:
        total = max(self.linguistic, 0.0) + max(self.acoustic_ser, 0.0) + max(self.prosody, 0.0)
        if total <= 0:
            return EnsembleWeights(1 / 3, 1 / 3, 1 / 3)
        return EnsembleWeights(
            linguistic=max(self.linguistic, 0.0) / total,
            acoustic_ser=max(self.acoustic_ser, 0.0) / total,
            prosody=max(self.prosody, 0.0) / total,
        )

    def as_dict(self) -> dict[str, float]:
        n = self.normalized()
        return {
            "linguistic": n.linguistic,
            "acoustic_ser": n.acoustic_ser,
            "prosody": n.prosody,
        }


# Small predeclared hybrid weight sets — not a search over n=3 labels.
FUSION_WEIGHT_PRESETS: dict[str, EnsembleWeights] = {
    "balanced": EnsembleWeights(linguistic=0.35, acoustic_ser=0.40, prosody=0.25),
    "ser_priority": EnsembleWeights(linguistic=0.25, acoustic_ser=0.55, prosody=0.20),
    "semantic_priority": EnsembleWeights(linguistic=0.50, acoustic_ser=0.35, prosody=0.15),
}


@dataclass(frozen=True)
class CalibrationConfig:
    """
    Soft decision / confidence knobs for the fusion engine.

    Production defaults must never encode individual labeled-call outcomes.
    """

    weights: EnsembleWeights = field(
        default_factory=lambda: FUSION_WEIGHT_PRESETS["ser_priority"].normalized()
    )

    # Provider reliability priors (multiplied by live confidence when available)
    linguistic_reliability: float = 0.80
    acoustic_ser_reliability: float = 0.85
    prosody_reliability: float = 0.50
    missing_source_reliability: float = 0.0
    quality_reliability_slight: float = 0.88
    quality_reliability_severe: float = 0.65
    role_uncertain_reliability: float = 0.82

    # Temperature on the mixed distribution (1.0 = unchanged; >1 softens)
    temperature: float = 1.0

    # Soft decision thresholds (mass / margins — not hard-coded call labels)
    neutral_entropy_threshold: float = 1.40
    neutral_disagreement_threshold: float = 0.72
    neutral_margin: float = 0.05
    strong_provider_peak: float = 0.38

    satisfied_min_mass: float = 0.26
    satisfied_positive_margin: float = 0.04

    frustrated_min_mass: float = 0.20
    upset_min_mass: float = 0.24
    upset_vs_frustrated_margin: float = 0.06
    # Distressed must clear a meaningfully higher bar than frustrated.
    distressed_min_mass: float = 0.36
    distressed_vs_frustrated_margin: float = 0.10
    distressed_min_provider_agreement: float = 0.40

    # Intensity — from escalation/agreement/persistence, not tone-id uncertainty
    intensity_medium_non_neutral_mass: float = 0.28
    intensity_high_non_neutral_mass: float = 0.48
    intensity_nn_weight: float = 0.40
    intensity_prosody_blend: float = 0.20
    intensity_escalation_weight: float = 0.30
    intensity_agreement_weight: float = 0.10
    intensity_high_nn_floor: float = 0.42
    intensity_high_escalation_floor: float = 0.45

    # Confidence model — represents uncertainty; falls when evidence is weak/conflicted
    confidence_base: float = 0.48
    disagreement_penalty: float = 0.30
    quality_penalty_slight: float = 0.10
    quality_penalty_severe: float = 0.22
    sparse_speech_ratio: float = 0.15
    sparse_speech_penalty: float = 0.15
    diffuse_entropy_threshold: float = 1.15
    diffuse_penalty: float = 0.20
    failure_penalty: float = 0.15
    agreement_bonus: float = 0.12
    role_uncertainty_penalty: float = 0.18
    confidence_floor: float = 0.05
    confidence_ceiling: float = 0.92
    prosody_only_confidence_cap: float = 0.48

    # Segment → call aggregation (emotion segments)
    segment_duration_power: float = 0.7
    segment_escalation_boost: float = 2.5
    segment_escalation_threshold: float = 0.32
    # Parallel positive boost so short satisfied sections survive long-call averaging.
    segment_positive_boost: float = 2.6
    segment_positive_threshold: float = 0.24
    # Allow near-peak satisfied mass (not only hard argmax) to keep influence —
    # telephony semantic models often leave neutral slightly ahead of joy/positive.
    segment_positive_near_peak_ratio: float = 0.55
    # After duration-weighted mix, blend a capped max-pool of satisfied mass so
    # one short clear positive section registers without dominating the call.
    segment_positive_maxpool_blend: float = 0.22
    segment_max_weight_fraction: float = 0.40
    segment_min_seconds: float = 0.25

    def with_weights(self, weights: EnsembleWeights) -> CalibrationConfig:
        return replace(self, weights=weights.normalized())
