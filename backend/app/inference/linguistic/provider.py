"""Linguistic analysis provider: local transcription + text emotion evidence.

Does not finalize fusion with acoustic Baseline V1 — returns evidence only.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

from app.audio.models import AudioClip
from app.inference.evidence import InternalEvidence
from app.inference.fusion.config import CalibrationConfig
from app.inference.linguistic.emotion_text import (
    TextEmotionConfig,
    TextEmotionProvider,
    build_text_emotion_provider,
)
from app.inference.linguistic.models import LinguisticAnalysisResult
from app.inference.linguistic.segment_emotion import (
    analyze_text_spans,
    spans_from_plain_text,
    spans_from_transcript_segments,
)
from app.inference.linguistic.transcription import (
    TranscriptionConfig,
    TranscriptionProvider,
    build_transcription_provider,
)


class LinguisticAnalysisProvider:
    """
    Local-only linguistic pathway.

    1) Transcribe with a configurable open-source ASR engine.
    2) Run a local text emotion/sentiment classifier (optionally segment-wise).
    3) Soft-map native scores into the contract taxonomy (probability-like evidence).
    """

    name = "linguistic_v1"
    version = "0.2.0"

    def __init__(
        self,
        *,
        transcription: TranscriptionProvider | None = None,
        text_emotion: TextEmotionProvider | None = None,
        transcription_config: TranscriptionConfig | None = None,
        text_emotion_config: TextEmotionConfig | None = None,
        calibration: CalibrationConfig | None = None,
    ) -> None:
        self.transcription_config = transcription_config or TranscriptionConfig()
        self.text_emotion_config = text_emotion_config or TextEmotionConfig()
        self.transcription = transcription or build_transcription_provider(
            self.transcription_config
        )
        self.text_emotion = text_emotion or build_text_emotion_provider(
            self.text_emotion_config
        )
        self.calibration = calibration or CalibrationConfig()

    def analyze(self, clip: AudioClip) -> LinguisticAnalysisResult:
        started = perf_counter()
        transcript = self.transcription.transcribe(clip)
        emotion, _debug = self._score_transcript(transcript.text, transcript.segments)
        total_ms = (perf_counter() - started) * 1000.0
        return LinguisticAnalysisResult(
            transcript=transcript,
            emotion=emotion,
            total_latency_ms=total_ms,
            provider_name=self.name,
            provider_version=self.version,
        )

    def _score_transcript(
        self,
        text: str,
        segments: list[Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if not self.text_emotion_config.segment_aggregation:
            evidence = self.text_emotion.analyze_text(text)
            return evidence, {"mode": "whole_text"}
        spans = spans_from_transcript_segments(segments or [])
        if len(spans) < 2:
            spans = spans_from_plain_text(text)
        if len(spans) <= 1:
            evidence = self.text_emotion.analyze_text(text)
            return evidence, {"mode": "whole_text_single_span"}
        return analyze_text_spans(
            self.text_emotion,
            spans,
            calibration=self.calibration,
        )

    def attach_to_evidence(
        self,
        evidence: InternalEvidence,
        analysis: LinguisticAnalysisResult,
    ) -> InternalEvidence:
        """Store linguistic evidence on InternalEvidence without choosing a final tone."""
        probs = analysis.emotion.probabilities
        scores = {
            f"linguistic_{tone}": float(probs.get(tone, 0.0))
            for tone in ("neutral", "satisfied", "frustrated", "upset", "distressed")
        }
        scores["transcription_latency_ms"] = float(analysis.transcript.latency_ms)
        scores["linguistic_emotion_latency_ms"] = float(analysis.emotion.latency_ms)
        scores["linguistic_total_latency_ms"] = float(analysis.total_latency_ms)
        merged = dict(evidence.component_scores)
        merged.update(scores)
        return evidence.model_copy(
            update={
                "transcript_text": analysis.transcript.text,
                "transcript_language": analysis.transcript.language,
                "transcript_segments": [seg.model_dump() for seg in analysis.transcript.segments],
                "linguistic_emotion": analysis.emotion.model_dump(),
                "component_scores": merged,
            }
        )
