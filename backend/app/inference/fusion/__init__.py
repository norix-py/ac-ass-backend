"""Central decision / fusion layer for AutoAce predictions."""

from app.inference.fusion.aggregation import (
    CallAggregationResult,
    EmotionSegment,
    aggregate_emotion_segments,
)
from app.inference.fusion.config import (
    FUSION_WEIGHT_PRESETS,
    CalibrationConfig,
    EnsembleWeights,
    TONE_ORDER,
)
from app.inference.fusion.engine import FusionEngine, fuse_partials, normalize_noise
from app.inference.fusion.emotion import (
    EmotionFusionTrace,
    ProviderVote,
    collect_provider_votes,
    fuse_emotion,
    fuse_emotion_votes,
)

__all__ = [
    "CallAggregationResult",
    "CalibrationConfig",
    "EmotionFusionTrace",
    "EmotionSegment",
    "EnsembleWeights",
    "FUSION_WEIGHT_PRESETS",
    "FusionEngine",
    "ProviderVote",
    "TONE_ORDER",
    "aggregate_emotion_segments",
    "collect_provider_votes",
    "fuse_emotion",
    "fuse_emotion_votes",
    "fuse_partials",
    "normalize_noise",
]
