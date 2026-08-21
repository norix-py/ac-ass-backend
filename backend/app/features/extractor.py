"""Feature extraction entry points for clips and segments."""

from __future__ import annotations

from app.audio.models import AudioClip, AudioSegment
from app.features.acoustic import AcousticFeatures, FeatureConfig, extract_acoustic_features


def extract_features(
    clip: AudioClip,
    *,
    config: FeatureConfig | None = None,
) -> AcousticFeatures:
    return extract_acoustic_features(clip.as_float32(), clip.sample_rate, config=config)


def extract_segment_features(
    segment: AudioSegment,
    *,
    config: FeatureConfig | None = None,
) -> AcousticFeatures:
    return extract_acoustic_features(segment.as_float32(), segment.sample_rate, config=config)
