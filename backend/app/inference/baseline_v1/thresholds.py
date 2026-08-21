"""Baseline V1 decision thresholds. Loaded from Settings / env — no magic constants in components."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaselineThresholds:
    # Noise (meaningful vs barely perceptible)
    noise_snr_present_db: float = 18.0
    noise_flatness_present: float = 0.35
    noise_severity_high_snr_db: float = 6.0
    noise_severity_medium_snr_db: float = 12.0
    noise_type_default: str = "broadband background noise"

    # Quality
    quality_clipping_slight: float = 0.01
    quality_clipping_severe: float = 0.05
    quality_low_rms: float = 0.005
    quality_bandwidth_ratio_muffled: float = 0.25
    quality_discontinuity_slight: float = 0.02
    quality_discontinuity_severe: float = 0.08

    # Silence
    long_silence_seconds: float = 4.0
    silence_frame_rms: float = 0.01

    # Overlap (conservative heuristic)
    overlap_score_threshold: float = 0.55
    overlap_min_active_ratio: float = 0.25

    # Emotion intensity / tone — NEVER driven by absolute loudness alone
    intensity_medium_score: float = 0.45
    intensity_high_score: float = 0.7
    tone_non_neutral_score: float = 0.55
    # Prosody cues for non-neutral (relative dynamics)
    prosody_energy_cv_cue: float = 0.85
    prosody_pitch_cv_cue: float = 0.55
    prosody_zcr_cv_cue: float = 0.7
    prosody_speaking_rate_cue: float = 3.5
