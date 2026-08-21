"""Speaker-aware analysis pipeline: channels → diarization → roles → customer emotion."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.audio.models import AudioClip
from app.inference.speakers.aggregation import (
    CustomerAggregationConfig,
    aggregate_role_emotion,
)
from app.inference.speakers.channels import analyze_channel_independence
from app.inference.speakers.diarization import (
    DiarizationConfig,
    diarize_turns,
    segments_from_independent_channels,
)
from app.inference.speakers.models import SpeakerAnalysisResult, SpeakerSegment, empty_tone_probs
from app.inference.speakers.roles import RoleResolutionConfig, build_tracks, resolve_roles
from app.inference.speakers.segment_emotion import (
    attach_transcripts_by_overlap,
    score_segments_with_prosody,
)


SegmentEmotionScorer = Callable[[list[SpeakerSegment], AudioClip], list[SpeakerSegment]]


@dataclass(frozen=True)
class SpeakerPipelineConfig:
    enabled: bool = True
    channel_corr_max: float = 0.35
    channel_exclusive_min: float = 0.12
    roles: RoleResolutionConfig | None = None
    diarization: DiarizationConfig | None = None
    aggregation: CustomerAggregationConfig | None = None
    # When True (default), score each turn with local prosody instead of
    # broadcasting an identical clip-level distribution onto every speaker.
    per_segment_prosody: bool = True


class SpeakerAwareAnalyzer:
    """
    Prefer independent call channels when they truly separate participants.
    Otherwise run lightweight local turn diarization + clustering.
    """

    def __init__(self, config: SpeakerPipelineConfig | None = None) -> None:
        self.config = config or SpeakerPipelineConfig()

    def analyze(
        self,
        clip: AudioClip,
        *,
        clip_emotion_probs: Mapping[str, float] | None = None,
        transcript_segments: Sequence[Mapping[str, Any]] | None = None,
        segment_scorer: SegmentEmotionScorer | None = None,
        role_config_override: RoleResolutionConfig | None = None,
    ) -> SpeakerAnalysisResult:
        if not self.config.enabled:
            return SpeakerAnalysisResult(enabled=False, notes=["speaker_analysis_disabled"])

        multi = getattr(clip, "multichannel_samples", None)
        channel_info = analyze_channel_independence(
            multi,
            corr_max=self.config.channel_corr_max,
            exclusive_min=self.config.channel_exclusive_min,
        )
        notes: list[str] = []
        method = "none"
        segments: list[SpeakerSegment] = []

        if channel_info.independent_enough and multi is not None:
            segments = segments_from_independent_channels(
                np.asarray(multi, dtype=np.float32),
                clip.sample_rate,
            )
            method = "channel"
            notes.append("independent_stereo_channels")
        else:
            if channel_info.channels >= 2 and not channel_info.independent_enough:
                notes.append(
                    "stereo_present_but_channels_not_independent;"
                    f"corr={channel_info.channel_correlation}"
                )
            wave = clip.as_float32()
            segments, dnote = diarize_turns(
                wave,
                clip.sample_rate,
                config=self.config.diarization or DiarizationConfig(),
            )
            method = "diarization" if segments else "none"
            notes.append(dnote)

        if transcript_segments:
            segments = attach_transcripts_by_overlap(segments, list(transcript_segments))

        role_cfg = role_config_override or self.config.roles or RoleResolutionConfig()
        roles = resolve_roles(
            segments,
            config=role_cfg,
            separation_method=method,
        )
        tracks = build_tracks(segments, roles)

        if segment_scorer is not None:
            segments = segment_scorer(segments, clip)
            notes.append("custom_segment_scorer")
        elif self.config.per_segment_prosody and segments:
            segments = score_segments_with_prosody(
                segments,
                fallback_wave=clip.as_float32(),
                sample_rate=clip.sample_rate,
            )
            notes.append("per_segment_prosody")
        else:
            probs = dict(clip_emotion_probs or empty_tone_probs())
            if not any(float(v) > 0 for v in probs.values()):
                probs = empty_tone_probs()
                probs["neutral"] = 1.0
            from app.inference.speakers.aggregation import (
                attach_segment_emotion_from_clip_distribution,
            )

            segments = attach_segment_emotion_from_clip_distribution(segments, probs)
            notes.append("clip_level_broadcast")

        # Re-resolve tracks after emotion attachment (roles unchanged).
        tracks = build_tracks(segments, roles)

        agg_cfg = self.config.aggregation or CustomerAggregationConfig()
        customer_emotion = aggregate_role_emotion(
            segments, speaker_id=roles.customer_speaker_id, config=agg_cfg
        )
        agent_emotion = aggregate_role_emotion(
            segments, speaker_id=roles.agent_speaker_id, config=agg_cfg
        )
        other_ids = [
            t.speaker_id
            for t in tracks
            if t.speaker_id not in {roles.customer_speaker_id, roles.agent_speaker_id}
        ]
        other_emotion: dict[str, Any] = (
            aggregate_role_emotion(segments, speaker_id=other_ids[0], config=agg_cfg)
            if other_ids
            else {"available": False, "probabilities": empty_tone_probs()}
        )

        if roles.uncertain:
            notes.append("customer_role_uncertain")

        return SpeakerAnalysisResult(
            enabled=True,
            channel_info=channel_info,
            separation_method=method,
            segments=segments,
            tracks=tracks,
            roles=roles,
            customer_emotion=customer_emotion,
            agent_emotion=agent_emotion,
            other_emotion=other_emotion,
            notes=notes,
        )
