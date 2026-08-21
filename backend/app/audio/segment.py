"""Configurable segmentation with overlap so short events near boundaries are not lost."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.audio.models import AudioClip, AudioSegment


@dataclass(frozen=True)
class SegmentConfig:
    """Segmentation thresholds. All important values live in configuration, not call sites."""

    enabled: bool = True
    max_duration_seconds: float = 30.0
    hop_seconds: float = 15.0
    min_duration_seconds: float = 1.0
    boundary_guard_seconds: float = 0.25

    def __post_init__(self) -> None:
        if self.max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be > 0")
        if self.hop_seconds <= 0:
            raise ValueError("hop_seconds must be > 0")
        if self.min_duration_seconds <= 0:
            raise ValueError("min_duration_seconds must be > 0")
        if self.boundary_guard_seconds < 0:
            raise ValueError("boundary_guard_seconds must be >= 0")
        if self.hop_seconds > self.max_duration_seconds:
            raise ValueError("hop_seconds must be <= max_duration_seconds to preserve overlap")


def segment_clip(clip: AudioClip, config: SegmentConfig | None = None) -> list[AudioSegment]:
    """
    Split a clip into analysis windows.

    Overlap = max_duration - hop. Overlap plus a small boundary guard expands each window
    slightly so short emotional bursts near edges appear in at least one segment.
    """
    config = config or SegmentConfig()
    samples = clip.as_float32()
    sr = clip.sample_rate
    duration = clip.duration_seconds

    if (not config.enabled) or duration <= config.max_duration_seconds + 1e-9:
        return [
            AudioSegment(
                clip_original_filename=clip.original_filename,
                segment_index=0,
                start_seconds=0.0,
                end_seconds=duration,
                sample_rate=sr,
                samples=samples,
                overlap_seconds=0.0,
            )
        ]

    window = config.max_duration_seconds
    hop = config.hop_seconds
    overlap = max(0.0, window - hop)
    guard = config.boundary_guard_seconds

    starts: list[float] = []
    t = 0.0
    while t < duration:
        starts.append(t)
        if t + window >= duration:
            break
        t += hop

    segments: list[AudioSegment] = []
    for index, start in enumerate(starts):
        raw_end = min(duration, start + window)
        guarded_start = max(0.0, start - (guard if index > 0 else 0.0))
        guarded_end = min(duration, raw_end + (guard if raw_end < duration else 0.0))

        if guarded_end - guarded_start < config.min_duration_seconds and index > 0:
            # Merge a tiny trailing stub into the previous segment by extending it.
            prev = segments[-1]
            prev_end = max(prev.end_seconds, guarded_end)
            prev_samples = samples[int(prev.start_seconds * sr) : int(prev_end * sr)]
            segments[-1] = AudioSegment(
                clip_original_filename=clip.original_filename,
                segment_index=prev.segment_index,
                start_seconds=prev.start_seconds,
                end_seconds=prev_end,
                sample_rate=sr,
                samples=prev_samples.copy(),
                overlap_seconds=prev.overlap_seconds,
            )
            continue

        start_idx = int(round(guarded_start * sr))
        end_idx = int(round(guarded_end * sr))
        end_idx = max(start_idx + 1, min(len(samples), end_idx))
        window_samples = samples[start_idx:end_idx].copy()
        segments.append(
            AudioSegment(
                clip_original_filename=clip.original_filename,
                segment_index=len(segments),
                start_seconds=start_idx / sr,
                end_seconds=end_idx / sr,
                sample_rate=sr,
                samples=window_samples,
                overlap_seconds=overlap if index > 0 else 0.0,
            )
        )

    if not segments:
        segments.append(
            AudioSegment(
                clip_original_filename=clip.original_filename,
                segment_index=0,
                start_seconds=0.0,
                end_seconds=duration,
                sample_rate=sr,
                samples=samples,
                overlap_seconds=0.0,
            )
        )

    return segments


def segment_covers_time(segments: list[AudioSegment], time_seconds: float) -> bool:
    """Utility for tests: true if any segment covers the timestamp."""
    return any(seg.start_seconds <= time_seconds <= seg.end_seconds for seg in segments)
