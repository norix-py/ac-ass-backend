"""Thresholds for non-emotion analysis. Independent of emotional tone."""

from __future__ import annotations

from dataclasses import dataclass, field


NORMALIZED_NOISE_TYPES: tuple[str, ...] = (
    "office chatter",
    "music",
    "road noise",
    "TV",
    "keyboard typing",
    "wind",
    "mechanical noise",
    "sharp static",
)


@dataclass(frozen=True)
class NonEmotionThresholds:
    # VAD
    vad_frame_ms: float = 20.0
    vad_hop_ms: float = 10.0
    vad_energy_db_offset: float = 8.0  # frames below noise_floor + offset → non-speech
    vad_min_speech_ms: float = 80.0
    vad_min_nonspeech_ms: float = 80.0

    # Background noise — VAD nonspeech islands
    noise_nonspeech_rms_ratio: float = 0.25  # nonspeech_rms / speech_rms
    noise_floor_snr_present_db: float = 22.0
    noise_flatness_nonspeech: float = 0.22
    noise_min_nonspeech_ratio: float = 0.05
    noise_min_nonspeech_rms: float = 0.008
    noise_min_speech_ratio: float = 0.08  # below this → require broadband flatness
    # Under-speech / persistent residual noise (TV, static concurrent with talk)
    noise_residual_ratio_present: float = 0.12
    noise_residual_hf_ratio_present: float = 0.18
    noise_persistent_floor_ratio: float = 0.12  # quiet-frame RMS / speech RMS
    noise_transient_rate_present: float = 0.06  # fraction of frames with impulsive HF
    noise_type_min_confidence: float = 0.45
    noise_unspecified_label: str = "unspecified background noise"
    noise_severity_high_snr_db: float = 6.0
    noise_severity_medium_snr_db: float = 14.0
    noise_severity_high_ratio: float = 0.75
    noise_severity_medium_ratio: float = 0.40
    noise_severity_residual_high: float = 0.28
    noise_severity_residual_medium: float = 0.12

    # Audio quality — ordinary telephony bandwidth/codec is NOT impairment alone
    quality_clipping_slight: float = 0.01
    quality_clipping_severe: float = 0.05
    quality_low_rms: float = 0.008
    # Below this is narrower than typical telephony at 16 kHz analysis (~300–3400 Hz)
    quality_bandwidth_ratio_muffled: float = 0.12
    quality_discontinuity_slight: float = 0.02
    quality_discontinuity_severe: float = 0.08
    quality_static_flatness: float = 0.65
    quality_echo_ratio: float = 0.45
    quality_dead_region_ratio: float = 0.45
    # Crest on speech frames; alone only counts if extreme
    quality_distortion_crest: float = 18.0
    quality_distortion_crest_with_support: float = 12.0
    quality_min_slight_cues: int = 2  # need this many slight cues unless one severe

    # Overlap — simultaneous speech preferred; residual is secondary
    overlap_score_threshold: float = 0.30
    overlap_min_active_ratio: float = 0.15
    overlap_min_duration_seconds: float = 0.35
    overlap_sustained_duration_seconds: float = 1.5
    overlap_sustained_score_threshold: float = 0.26
    overlap_channel_exclusive_corr_max: float = 0.45
    overlap_dual_activity_min_seconds: float = 0.25

    # Long silence — contiguous dead-air only; ordinary turn pauses ignored
    silence_absolute_seconds: float = 5.0
    silence_relative_fraction: float = 0.18
    silence_min_call_seconds: float = 8.0
    silence_ignore_edge_seconds: float = 1.5
    silence_conversational_pause_seconds: float = 2.0
    silence_dead_air_rms_factor: float = 1.8  # vs noise floor; true dead air stays near floor
    # Outlier vs typical pauses: longest should dominate the median mid-call gap
    silence_outlier_vs_median: float = 5.0

    # Event classifier
    event_enabled: bool = True
    event_engine: str = "heuristic"  # heuristic | stub | transformers | off
    event_model_name: str = ""
    event_min_confidence: float = 0.45

    normalized_noise_types: tuple[str, ...] = field(default_factory=lambda: NORMALIZED_NOISE_TYPES)
