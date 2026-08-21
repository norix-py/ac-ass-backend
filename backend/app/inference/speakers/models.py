"""Speaker-aware models. Internal only — not part of the nine-field contract."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


SpeakerRole = Literal["customer", "agent", "other", "unknown"]


class SpeakerSegment(BaseModel):
    """One contiguous stretch attributed to a single speaker."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    speaker_id: str
    start_time: float = Field(ge=0.0)
    end_time: float = Field(gt=0.0)
    # Optional in-memory waveform reference (not serialized by default dumps).
    waveform: Any | None = None
    sample_rate: int | None = None
    transcript: str = ""
    emotion_evidence: dict[str, Any] = Field(default_factory=dict)
    source: str = "unknown"  # channel | diarization | metadata
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    def model_dump_safe(self) -> dict[str, Any]:
        """Serialize without embedding raw waveform samples."""
        payload = self.model_dump(mode="json", exclude={"waveform"})
        payload["duration"] = self.duration
        payload["has_waveform"] = self.waveform is not None
        return payload


class SpeakerTrack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speaker_id: str
    role: SpeakerRole = "unknown"
    role_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    total_speech_seconds: float = 0.0
    segment_count: int = 0


class RoleAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_speaker_id: str | None = None
    agent_speaker_id: str | None = None
    role_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    method: str = "unresolved"
    uncertain: bool = True
    rationale: str = ""
    speaker_roles: dict[str, SpeakerRole] = Field(default_factory=dict)


class ChannelSeparationInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channels: int = 1
    channel_correlation: float | None = None
    exclusive_activity_a: float | None = None
    exclusive_activity_b: float | None = None
    independent_enough: bool = False
    method: str = "mono"


class SpeakerAnalysisResult(BaseModel):
    """Full internal speaker analysis for one clip."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    channel_info: ChannelSeparationInfo = Field(default_factory=ChannelSeparationInfo)
    separation_method: str = "none"  # channel | diarization | none
    segments: list[SpeakerSegment] = Field(default_factory=list)
    tracks: list[SpeakerTrack] = Field(default_factory=list)
    roles: RoleAssignment = Field(default_factory=RoleAssignment)
    customer_emotion: dict[str, Any] = Field(default_factory=dict)
    agent_emotion: dict[str, Any] = Field(default_factory=dict)
    other_emotion: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    def to_debug_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "channel_info": self.channel_info.model_dump(mode="json"),
            "separation_method": self.separation_method,
            "segments": [s.model_dump_safe() for s in self.segments],
            "tracks": [t.model_dump(mode="json") for t in self.tracks],
            "roles": self.roles.model_dump(mode="json"),
            "customer_emotion": self.customer_emotion,
            "agent_emotion": self.agent_emotion,
            "other_emotion": self.other_emotion,
            "notes": list(self.notes),
        }


def empty_tone_probs() -> dict[str, float]:
    return {
        "neutral": 0.0,
        "satisfied": 0.0,
        "frustrated": 0.0,
        "upset": 0.0,
        "distressed": 0.0,
    }


def slice_waveform(
    samples: np.ndarray,
    sample_rate: int,
    start: float,
    end: float,
) -> np.ndarray:
    wave = np.asarray(samples, dtype=np.float32).reshape(-1)
    i0 = max(0, int(round(start * sample_rate)))
    i1 = min(wave.shape[0], int(round(end * sample_rate)))
    if i1 <= i0:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(wave[i0:i1], dtype=np.float32)
