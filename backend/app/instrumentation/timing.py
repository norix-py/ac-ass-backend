"""Structured pipeline timing for inference cost/latency claims."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter, process_time
from typing import Any


@dataclass
class PipelineTimings:
    """Wall-clock stage timings in milliseconds (None = stage not run)."""

    audio_duration_seconds: float = 0.0
    decode_ms: float | None = None
    features_ms: float | None = None
    preprocessing_ms: float | None = None
    transcription_ms: float | None = None
    text_emotion_ms: float | None = None
    emotion_model_ms: float | None = None  # acoustic SER and/or prosody emotion
    acoustic_ser_ms: float | None = None
    prosody_emotion_ms: float | None = None
    noise_model_ms: float | None = None
    quality_analysis_ms: float | None = None
    overlap_ms: float | None = None
    silence_ms: float | None = None
    non_emotion_ms: float | None = None
    vad_ms: float | None = None
    speaker_analysis_ms: float | None = None
    fusion_ms: float | None = None
    total_ms: float = 0.0
    process_cpu_ms: float | None = None
    device: str = "cpu"
    notes: list[str] = field(default_factory=list)

    def finalize(self) -> PipelineTimings:
        decode = self.decode_ms or 0.0
        features = self.features_ms or 0.0
        if self.preprocessing_ms is None and (self.decode_ms is not None or self.features_ms is not None):
            self.preprocessing_ms = decode + features

        emotion_parts = [
            ms for ms in (self.acoustic_ser_ms, self.prosody_emotion_ms) if ms is not None
        ]
        if self.emotion_model_ms is None and emotion_parts:
            self.emotion_model_ms = sum(emotion_parts)

        if self.non_emotion_ms is None:
            parts = [
                ms
                for ms in (
                    self.noise_model_ms,
                    self.quality_analysis_ms,
                    self.overlap_ms,
                    self.silence_ms,
                )
                if ms is not None
            ]
            if parts:
                self.non_emotion_ms = sum(parts)
        return self

    @property
    def real_time_factor(self) -> float:
        """processing_seconds / audio_seconds. Lower is faster."""
        audio_s = max(float(self.audio_duration_seconds), 1e-9)
        return (float(self.total_ms) / 1000.0) / audio_s

    @property
    def ms_per_audio_minute(self) -> float:
        minutes = max(float(self.audio_duration_seconds) / 60.0, 1e-9)
        return float(self.total_ms) / minutes

    def to_dict(self) -> dict[str, Any]:
        self.finalize()
        payload = asdict(self)
        payload["real_time_factor"] = round(self.real_time_factor, 6)
        payload["ms_per_audio_minute"] = round(self.ms_per_audio_minute, 3)
        return payload


class TimedSection:
    """Context manager that records wall and optional process CPU time."""

    def __init__(self) -> None:
        self.wall_ms = 0.0
        self.cpu_ms = 0.0
        self._wall0 = 0.0
        self._cpu0 = 0.0

    def __enter__(self) -> TimedSection:
        self._wall0 = perf_counter()
        self._cpu0 = process_time()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.wall_ms = (perf_counter() - self._wall0) * 1000.0
        self.cpu_ms = (process_time() - self._cpu0) * 1000.0
