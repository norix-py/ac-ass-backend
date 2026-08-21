from enum import Enum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONTRACT_FIELDS: tuple[str, ...] = (
    "emotional_tone",
    "emotional_intensity",
    "background_noise_present",
    "background_noise_type",
    "background_noise_severity",
    "audio_quality",
    "speaker_overlap_present",
    "long_silence_present",
    "confidence",
)


class EmotionalTone(str, Enum):
    NEUTRAL = "neutral"
    SATISFIED = "satisfied"
    FRUSTRATED = "frustrated"
    UPSET = "upset"
    DISTRESSED = "distressed"


class EmotionalIntensity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class BackgroundNoiseSeverity(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class AudioQuality(str, Enum):
    CLEAR = "clear"
    SLIGHTLY_IMPAIRED = "slightly_impaired"
    SEVERELY_IMPAIRED = "severely_impaired"


class PredictionResult(BaseModel):
    """Canonical external prediction object. Exactly the trial output contract."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    emotional_tone: EmotionalTone
    emotional_intensity: EmotionalIntensity
    background_noise_present: bool
    background_noise_type: str = ""
    background_noise_severity: BackgroundNoiseSeverity
    audio_quality: AudioQuality
    speaker_overlap_present: bool
    long_silence_present: bool
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("background_noise_type")
    @classmethod
    def normalize_noise_type(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def enforce_noise_invariants(self) -> Self:
        if not self.background_noise_present:
            if self.background_noise_type != "":
                raise ValueError(
                    "background_noise_type must be \"\" when background_noise_present is false"
                )
            if self.background_noise_severity != BackgroundNoiseSeverity.NONE:
                raise ValueError(
                    "background_noise_severity must be none when background_noise_present is false"
                )
        else:
            if self.background_noise_type == "":
                raise ValueError(
                    "background_noise_type must describe the dominant noise when present"
                )
            if self.background_noise_severity == BackgroundNoiseSeverity.NONE:
                raise ValueError(
                    "background_noise_severity cannot be none when background_noise_present is true"
                )
        return self

    def to_contract_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        return {field: payload[field] for field in CONTRACT_FIELDS}


# Backward-compatible name used in the foundation phase.
AnalysisResult = PredictionResult
