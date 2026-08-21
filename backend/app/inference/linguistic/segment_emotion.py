"""Segment-wise text emotion scoring with robust call-level aggregation.

Short, clearly positive (or escalated) segments can influence the call-level
distribution without letting a single noisy sentence dominate. No keyword rules.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from app.inference.fusion.aggregation import EmotionSegment, aggregate_emotion_segments
from app.inference.fusion.config import CalibrationConfig
from app.inference.linguistic.emotion_text import TextEmotionProvider
from app.inference.linguistic.mapping import map_source_scores
from app.inference.linguistic.models import LinguisticEmotionEvidence, TranscriptSegment

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class TimedTextSpan:
    text: str
    start_seconds: float
    end_seconds: float


def spans_from_transcript_segments(
    segments: Sequence[TranscriptSegment] | Sequence[dict[str, Any]],
) -> list[TimedTextSpan]:
    spans: list[TimedTextSpan] = []
    cursor = 0.0
    for seg in segments:
        if isinstance(seg, dict):
            text = str(seg.get("text") or "").strip()
            start = seg.get("start_seconds")
            end = seg.get("end_seconds")
        else:
            text = (seg.text or "").strip()
            start = seg.start_seconds
            end = seg.end_seconds
        if not text:
            continue
        if start is None or end is None:
            # Approximate duration from token count when ASR omitted timings.
            dur = max(0.4, min(12.0, 0.35 * max(1, len(text.split()))))
            start_f = cursor
            end_f = cursor + dur
            cursor = end_f
        else:
            start_f = float(start)
            end_f = max(float(end), start_f + 0.05)
            cursor = end_f
        spans.append(TimedTextSpan(text=text, start_seconds=start_f, end_seconds=end_f))
    return spans


def spans_from_plain_text(text: str) -> list[TimedTextSpan]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(cleaned) if p and p.strip()]
    if len(parts) <= 1:
        # Soft clause split on commas / conjunctions for long single sentences.
        soft = [p.strip() for p in re.split(r"\s*;\s*|\s+—\s+|\s+-\s+", cleaned) if p.strip()]
        parts = soft if len(soft) > 1 else [cleaned]
    spans: list[TimedTextSpan] = []
    cursor = 0.0
    for part in parts:
        words = max(1, len(part.split()))
        dur = max(0.35, min(10.0, 0.32 * words))
        spans.append(TimedTextSpan(text=part, start_seconds=cursor, end_seconds=cursor + dur))
        cursor += dur
    return spans


def spans_from_speaker_segments(
    segments: Sequence[Any],
) -> list[TimedTextSpan]:
    spans: list[TimedTextSpan] = []
    for seg in segments:
        text = str(getattr(seg, "transcript", "") or "").strip()
        if not text:
            continue
        start = float(getattr(seg, "start_time", 0.0) or 0.0)
        end = float(getattr(seg, "end_time", start) or start)
        if end <= start:
            end = start + max(0.4, min(12.0, 0.35 * max(1, len(text.split()))))
        spans.append(TimedTextSpan(text=text, start_seconds=start, end_seconds=end))
    return spans


def analyze_text_spans(
    provider: TextEmotionProvider,
    spans: Sequence[TimedTextSpan],
    *,
    calibration: CalibrationConfig | None = None,
) -> tuple[LinguisticEmotionEvidence, dict[str, Any]]:
    """Score each span independently and robustly aggregate to call level."""
    cfg = calibration or CalibrationConfig()
    if not spans:
        empty = map_source_scores(
            {"neutral": 1.0},
            source_model=getattr(provider, "name", ""),
            mapping_name="segment_aggregation",
            text_used="",
            latency_ms=0.0,
        )
        return empty, {"mode": "empty", "segment_count": 0}

    started = perf_counter()
    emotion_segments: list[EmotionSegment] = []
    per_span: list[dict[str, Any]] = []
    source_acc: dict[str, float] = {}
    source_model = ""
    mapping_name = "segment_aggregation"

    for span in spans:
        evidence = provider.analyze_text(span.text)
        source_model = evidence.source_model or source_model
        mapping_name = evidence.mapping_name or mapping_name
        for k, v in (evidence.source_scores or {}).items():
            source_acc[k] = source_acc.get(k, 0.0) + float(v)
        peak = max((evidence.probabilities or {}).values()) if evidence.probabilities else 0.0
        emotion_segments.append(
            EmotionSegment(
                start_seconds=span.start_seconds,
                end_seconds=span.end_seconds,
                probabilities=evidence.probabilities,
                score=float(peak),
                uncertainty=float(max(0.0, 1.0 - peak)),
            )
        )
        per_span.append(
            {
                "start_seconds": span.start_seconds,
                "end_seconds": span.end_seconds,
                "text": span.text[:240],
                "probabilities": dict(evidence.probabilities),
                "top_source": max(evidence.source_scores.items(), key=lambda kv: kv[1])[0]
                if evidence.source_scores
                else None,
            }
        )

    agg = aggregate_emotion_segments(emotion_segments, config=cfg)
    latency_ms = (perf_counter() - started) * 1000.0
    n = max(1, len(spans))
    mean_source = {k: v / n for k, v in source_acc.items()}
    joined = " ".join(s.text for s in spans)

    result = LinguisticEmotionEvidence(
        probabilities=agg.probabilities,
        source_scores=mean_source,
        source_model=source_model or getattr(provider, "name", ""),
        mapping_name=f"{mapping_name}+segment_agg",
        latency_ms=latency_ms,
        text_used=joined[:2000],
    ).normalized()

    debug = {
        "mode": "segment_aggregation",
        "segment_count": agg.segment_count,
        "top_tone": agg.top_tone,
        "aggregation_confidence": agg.confidence,
        "spans": per_span,
        "aggregated_probabilities": dict(agg.probabilities),
    }
    return result, debug
