"""Internal analysis evidence. Never returned by the public API unless debug is requested."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ProsodyEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Relative dynamics — not absolute loudness. Loudness must not drive tone.
    energy_cv: float = 0.0
    energy_range_db: float = 0.0
    zcr_cv: float = 0.0
    pitch_proxy_hz: float = 0.0
    pitch_proxy_cv: float = 0.0
    speaking_rate_proxy: float = 0.0
    active_ratio: float = 0.0


class InternalEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snr_db: float = 0.0
    clipping_ratio: float = 0.0
    silence_ratio: float = 0.0
    longest_silence_seconds: float = 0.0
    rms_energy: float = 0.0
    peak: float = 0.0
    crest_factor: float = 0.0
    zero_crossing_rate: float = 0.0
    spectral_centroid: float = 0.0
    spectral_bandwidth: float = 0.0
    spectral_rolloff: float = 0.0
    spectral_flatness: float = 0.0
    bandwidth_ratio: float = 0.0
    discontinuity_rate: float = 0.0
    overlap_score: float = 0.0
    prosody: ProsodyEvidence = Field(default_factory=ProsodyEvidence)
    component_scores: dict[str, float] = Field(default_factory=dict)
    # Linguistic pathway (optional; not a final prediction)
    transcript_text: str = ""
    transcript_language: str | None = None
    transcript_segments: list[dict[str, Any]] = Field(default_factory=list)
    linguistic_emotion: dict[str, Any] = Field(default_factory=dict)
    acoustic_ser: dict[str, Any] = Field(default_factory=dict)
    non_emotion: dict[str, Any] = Field(default_factory=dict)
    # Speaker / customer-role analysis (internal only; never part of the 9-field contract)
    speaker_analysis: dict[str, Any] = Field(default_factory=dict)
    fusion: dict[str, Any] = Field(default_factory=dict)
    timings: dict[str, Any] = Field(default_factory=dict)
    provider_name: str = ""
    provider_version: str = ""
    runtime_ms: float | None = None

    def to_debug_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
