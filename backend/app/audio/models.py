"""Canonical audio abstractions used by ingest, features, and later inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class SourceMetadata(BaseModel):
    """Probe metadata for the untouched original file."""

    model_config = ConfigDict(extra="forbid")

    container: str | None = None
    codec: str | None = None
    source_sample_rate: int | None = None
    channels: int | None = None
    bit_rate: int | None = None
    duration_seconds: float | None = None
    probe_tool: str = "unknown"


class AudioClip(BaseModel):
    """Canonical analysis representation. The original on-disk file is never modified."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    original_filename: str
    source_path: Path
    sample_rate: int
    samples: Any  # np.ndarray float32 mono (analysis mix)
    duration_seconds: float
    channels_analysis: int = 1
    peak_amplitude: float
    rms: float
    source: SourceMetadata = Field(default_factory=SourceMetadata)
    decode_ms: float | None = None
    # Optional preserved multi-channel analysis stream (N, C) float32 at sample_rate.
    # Used for speaker separation when channels are independent. Never required by
    # the public contract. May be None when source was mono or decode path collapsed early.
    multichannel_samples: Any | None = None

    @property
    def num_samples(self) -> int:
        return int(self.samples.shape[0])

    def as_float32(self) -> np.ndarray:
        array = np.asarray(self.samples, dtype=np.float32)
        if array.ndim != 1:
            raise ValueError("AudioClip.samples must be mono float32 (1-D)")
        return array

    def as_multichannel(self) -> np.ndarray | None:
        if self.multichannel_samples is None:
            return None
        data = np.asarray(self.multichannel_samples, dtype=np.float32)
        if data.ndim != 2:
            return None
        return data


class AudioSegment(BaseModel):
    """Time-bounded window over an AudioClip. Timestamps are in seconds on the clip timeline."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    clip_original_filename: str
    segment_index: int
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(gt=0.0)
    sample_rate: int
    samples: Any  # np.ndarray float32 mono
    overlap_seconds: float = Field(default=0.0, ge=0.0)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)

    @property
    def num_samples(self) -> int:
        return int(np.asarray(self.samples).shape[0])

    def as_float32(self) -> np.ndarray:
        return np.asarray(self.samples, dtype=np.float32)
