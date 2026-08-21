"""Internal models used by fusion, batch validation, and persistence.

These are not the public prediction contract. Emotion, noise, and quality stay
independent: loudness is not an anger signal, and poor quality is not noise.
"""

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.domain.schema import (
    AudioQuality,
    BackgroundNoiseSeverity,
    EmotionalIntensity,
    EmotionalTone,
    PredictionResult,
)


class FileStatus(str, Enum):
    PROCESSABLE = "processable"
    MISSING = "missing"
    UNMATCHED = "unmatched"
    UNSUPPORTED = "unsupported"
    DUPLICATE = "duplicate"
    NESTED = "nested"
    FAILED = "failed"


class EmotionPartial(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tone: EmotionalTone | None = None
    intensity: EmotionalIntensity | None = None
    distribution: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class NoisePartial(BaseModel):
    model_config = ConfigDict(extra="forbid")

    present: bool | None = None
    noise_type: str = ""
    severity: BackgroundNoiseSeverity | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class QualityPartial(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quality: AudioQuality | None = None
    reasons: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class OverlapPartial(BaseModel):
    model_config = ConfigDict(extra="forbid")

    present: bool | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class SilencePartial(BaseModel):
    model_config = ConfigDict(extra="forbid")

    present: bool | None = None
    longest_gap_seconds: float | None = Field(default=None, ge=0.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class FileIssue(BaseModel):
    original_filename: str
    code: str
    message: str


class BatchFileRecord(BaseModel):
    """Per-file batch record. A failure here never implies batch abort."""

    original_filename: str
    status: FileStatus
    stored_path: Path | None = None
    size_bytes: int | None = None
    expected: PredictionResult | None = None
    prediction: PredictionResult | None = None
    issues: list[FileIssue] = Field(default_factory=list)

    @property
    def processable(self) -> bool:
        return self.status == FileStatus.PROCESSABLE


class ManifestRow(BaseModel):
    line_number: int
    original_filename: str
    result_json_raw: str = ""
    expected: PredictionResult | None = None
    label_error: str | None = None
