"""Acoustic SER evidence models. Native pretrained labels stay internal."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.domain.schema import EmotionalTone


def empty_tone_probs() -> dict[str, float]:
    return {tone.value: 0.0 for tone in EmotionalTone}


class AcousticSegmentEmotion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment_index: int
    start_seconds: float
    end_seconds: float
    probabilities: dict[str, float] = Field(default_factory=empty_tone_probs)
    score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Peak mapped probability (confidence proxy for this segment).",
    )
    uncertainty: float = Field(default=0.0, ge=0.0, le=1.0)
    native_top_label: str | None = Field(
        default=None,
        description="Internal only — never copied into public PredictionResult.",
    )
    weight: float | None = None


class AcousticSerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segments: list[AcousticSegmentEmotion] = Field(default_factory=list)
    aggregated_probabilities: dict[str, float] = Field(default_factory=empty_tone_probs)
    aggregated_prediction: str = EmotionalTone.NEUTRAL.value
    provider_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    uncertainty: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = 0.0
    model_name: str = ""
    device: str = "cpu"
    fallback: bool = False
    fallback_reason: str | None = None
    provider_name: str = "acoustic_ser_v1"
    provider_version: str = "0.1.0"

    def to_debug_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
