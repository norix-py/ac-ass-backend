"""Speaker-aware emotion analysis (customer-focused)."""

from app.inference.speakers.aggregation import (
    CustomerAggregationConfig,
    aggregate_role_emotion,
    apply_role_uncertainty_to_confidence,
)
from app.inference.speakers.channels import analyze_channel_independence
from app.inference.speakers.diarization import DiarizationConfig, diarize_turns
from app.inference.speakers.models import (
    RoleAssignment,
    SpeakerAnalysisResult,
    SpeakerSegment,
)
from app.inference.speakers.pipeline import SpeakerAwareAnalyzer, SpeakerPipelineConfig
from app.inference.speakers.roles import RoleResolutionConfig, resolve_roles
from app.inference.speakers.segment_emotion import (
    attach_transcripts_by_overlap,
    score_segments_with_prosody,
)

__all__ = [
    "CustomerAggregationConfig",
    "DiarizationConfig",
    "RoleAssignment",
    "RoleResolutionConfig",
    "SpeakerAnalysisResult",
    "SpeakerAwareAnalyzer",
    "SpeakerPipelineConfig",
    "SpeakerSegment",
    "aggregate_role_emotion",
    "analyze_channel_independence",
    "apply_role_uncertainty_to_confidence",
    "attach_transcripts_by_overlap",
    "diarize_turns",
    "resolve_roles",
    "score_segments_with_prosody",
]
