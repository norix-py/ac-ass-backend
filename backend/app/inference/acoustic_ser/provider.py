"""Acoustic speech-emotion provider: segment → map → aggregate.

Independent of transcript semantics. Native labels never leave the provider
as public contract fields.
"""

from __future__ import annotations

import logging
from time import perf_counter

from app.audio.models import AudioClip
from app.audio.segment import SegmentConfig, segment_clip
from app.domain.schema import EmotionalTone
from app.inference.acoustic_ser.aggregation import (
    AggregationConfig,
    aggregate_segments,
    argmax_tone,
)
from app.inference.acoustic_ser.engine import (
    AcousticSerConfig,
    AcousticSerEngine,
    build_acoustic_ser_engine,
)
from app.inference.acoustic_ser.mapping import map_native_scores
from app.inference.acoustic_ser.models import (
    AcousticSegmentEmotion,
    AcousticSerResult,
    empty_tone_probs,
)
from app.inference.evidence import InternalEvidence

logger = logging.getLogger("autoace.acoustic_ser")


class AcousticSerProvider:
    """
    Pretrained acoustic SER behind the inference provider pattern.

    Returns normalized AutoAce taxonomy evidence + segment details.
    Falls back to a low-confidence neutral distribution if the model is unavailable.
    """

    name = "acoustic_ser_v1"
    version = "0.1.0"

    def __init__(
        self,
        *,
        config: AcousticSerConfig | None = None,
        engine: AcousticSerEngine | None = None,
        segment_config: SegmentConfig | None = None,
        strict: bool = False,
    ) -> None:
        self.config = config or AcousticSerConfig()
        self.engine = engine or build_acoustic_ser_engine(self.config)
        self.strict = bool(strict)
        self.segment_config = segment_config or SegmentConfig(
            enabled=True,
            max_duration_seconds=min(30.0, self.config.max_segment_seconds),
            hop_seconds=min(15.0, self.config.max_segment_seconds / 2.0),
            min_duration_seconds=1.0,
            boundary_guard_seconds=0.25,
        )
        self.aggregation = AggregationConfig(
            duration_power=self.config.duration_power,
            escalation_boost=self.config.escalation_boost,
            escalation_threshold=self.config.escalation_threshold,
            max_segment_weight_fraction=self.config.max_segment_weight_fraction,
            min_segment_seconds=self.config.min_segment_seconds,
        )

    def analyze(self, clip: AudioClip) -> AcousticSerResult:
        started = perf_counter()
        try:
            return self._analyze_or_raise(clip, started)
        except Exception as exc:  # noqa: BLE001 - optional graceful fallback
            if self.strict:
                raise RuntimeError(
                    f"Acoustic SER failed in strict mode: {exc}"
                ) from exc
            logger.warning("acoustic_ser_fallback reason=%s", type(exc).__name__)
            return self._fallback(started, reason=str(exc))

    def _analyze_or_raise(self, clip: AudioClip, started: float) -> AcousticSerResult:
        segments = segment_clip(clip, self.segment_config)
        mapped_segments: list[AcousticSegmentEmotion] = []
        device = getattr(self.engine, "device", "cpu")
        model_name = self.config.model_name

        for seg in segments:
            native = self.engine.predict_native(seg)
            probs, uncertainty, native_top = map_native_scores(
                native,
                preset=self.config.mapping_preset,
            )
            score = max(probs.values()) if probs else 0.0
            mapped_segments.append(
                AcousticSegmentEmotion(
                    segment_index=seg.segment_index,
                    start_seconds=seg.start_seconds,
                    end_seconds=seg.end_seconds,
                    probabilities=probs,
                    score=float(score),
                    uncertainty=float(uncertainty),
                    native_top_label=native_top,
                )
            )

        aggregated, confidence, unc, weighted = aggregate_segments(
            mapped_segments,
            config=self.aggregation,
        )
        latency_ms = (perf_counter() - started) * 1000.0
        return AcousticSerResult(
            segments=weighted,
            aggregated_probabilities=aggregated,
            aggregated_prediction=argmax_tone(aggregated),
            provider_confidence=confidence,
            uncertainty=unc,
            latency_ms=latency_ms,
            model_name=model_name if self.engine.name != "stub_acoustic_ser" else "stub",
            device=str(device),
            fallback=False,
            provider_name=self.name,
            provider_version=self.version,
        )

    def _fallback(self, started: float, *, reason: str) -> AcousticSerResult:
        probs = empty_tone_probs()
        probs[EmotionalTone.NEUTRAL.value] = 1.0
        return AcousticSerResult(
            segments=[],
            aggregated_probabilities=probs,
            aggregated_prediction=EmotionalTone.NEUTRAL.value,
            provider_confidence=0.15,
            uncertainty=1.0,
            latency_ms=(perf_counter() - started) * 1000.0,
            model_name=self.config.model_name,
            device="cpu",
            fallback=True,
            fallback_reason=reason,
            provider_name=self.name,
            provider_version=self.version,
        )

    def attach_to_evidence(
        self,
        evidence: InternalEvidence,
        result: AcousticSerResult,
    ) -> InternalEvidence:
        scores = {
            f"acoustic_ser_{tone}": float(result.aggregated_probabilities.get(tone, 0.0))
            for tone in ("neutral", "satisfied", "frustrated", "upset", "distressed")
        }
        scores["acoustic_ser_confidence"] = float(result.provider_confidence)
        scores["acoustic_ser_uncertainty"] = float(result.uncertainty)
        scores["acoustic_ser_latency_ms"] = float(result.latency_ms)
        scores["acoustic_ser_fallback"] = 1.0 if result.fallback else 0.0
        merged = dict(evidence.component_scores)
        merged.update(scores)
        # Strip native_top_label from public-ish evidence blob (keep segment times + mapped probs).
        safe_segments = []
        for seg in result.segments:
            dump = seg.model_dump()
            dump.pop("native_top_label", None)
            safe_segments.append(dump)
        return evidence.model_copy(
            update={
                "acoustic_ser": {
                    "aggregated_probabilities": result.aggregated_probabilities,
                    "aggregated_prediction": result.aggregated_prediction,
                    "provider_confidence": result.provider_confidence,
                    "uncertainty": result.uncertainty,
                    "segments": safe_segments,
                    "fallback": result.fallback,
                    "fallback_reason": result.fallback_reason,
                    "latency_ms": result.latency_ms,
                    "model_name": result.model_name,
                    "device": result.device,
                },
                "component_scores": merged,
            }
        )
