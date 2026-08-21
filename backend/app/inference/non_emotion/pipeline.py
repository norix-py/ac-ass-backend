"""Non-emotion analysis pipeline: noise, quality, overlap, long silence.

These heads are scored independently of emotional tone.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

from app.audio.models import AudioClip
from app.domain.internals import NoisePartial, OverlapPartial, QualityPartial, SilencePartial
from app.features.acoustic import FeatureConfig
from app.inference.evidence import InternalEvidence
from app.inference.non_emotion.events import AcousticEventClassifier, build_event_classifier
from app.inference.non_emotion.noise import analyze_noise
from app.inference.non_emotion.overlap import OverlapDetector, build_overlap_detector
from app.inference.non_emotion.quality import analyze_quality
from app.inference.non_emotion.silence import analyze_long_silence
from app.inference.non_emotion.thresholds import NonEmotionThresholds
from app.inference.non_emotion.vad import VadResult, run_vad


class NonEmotionResult(BaseModel):
    noise: NoisePartial
    quality: QualityPartial
    overlap: OverlapPartial
    silence: SilencePartial
    evidence: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    provider_name: str = "non_emotion_v1"
    provider_version: str = "1.1.0"


class NonEmotionAnalyzer:
    """Rigorous non-emotion pathway used by fusion / Baseline V1 heads."""

    name = "non_emotion_v1"
    version = "1.1.0"

    def __init__(
        self,
        *,
        thresholds: NonEmotionThresholds | None = None,
        feature_config: FeatureConfig | None = None,
        event_classifier: AcousticEventClassifier | None = None,
        overlap_detector: OverlapDetector | None = None,
    ) -> None:
        self.thresholds = thresholds or NonEmotionThresholds()
        self.feature_config = feature_config or FeatureConfig()
        self.event_classifier = event_classifier or build_event_classifier(self.thresholds)
        self.overlap_detector = overlap_detector or build_overlap_detector(self.thresholds)

    def analyze(self, clip: AudioClip) -> NonEmotionResult:
        started = perf_counter()
        wave = clip.as_float32()
        multi = clip.as_multichannel() if hasattr(clip, "as_multichannel") else None
        t0 = perf_counter()
        vad = run_vad(wave, clip.sample_rate, thresholds=self.thresholds)
        vad_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        noise, noise_ev = analyze_noise(
            vad,
            thresholds=self.thresholds,
            event_classifier=self.event_classifier,
            sample_rate=clip.sample_rate,
            wave=wave,
        )
        noise_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        quality, quality_ev = analyze_quality(
            wave,
            clip.sample_rate,
            vad,
            thresholds=self.thresholds,
            feature_config=self.feature_config,
        )
        quality_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        overlap, overlap_ev = self.overlap_detector.detect(
            wave, clip.sample_rate, vad, multichannel=multi
        )
        overlap_ms = (perf_counter() - t0) * 1000.0

        t0 = perf_counter()
        silence, silence_ev = analyze_long_silence(
            vad,
            clip.duration_seconds,
            thresholds=self.thresholds,
            wave=wave,
            sample_rate=clip.sample_rate,
        )
        silence_ms = (perf_counter() - t0) * 1000.0

        evidence = {
            "vad": {
                "speech_ratio": vad.speech_ratio,
                "nonspeech_ratio": vad.nonspeech_ratio,
                "snr_db": vad.snr_db,
                "noise_floor_rms": vad.noise_floor_rms,
                "longest_nonspeech_seconds": vad.longest_nonspeech_seconds,
                "nonspeech_flatness": vad.nonspeech_flatness,
            },
            "noise": noise_ev,
            "quality": quality_ev,
            "overlap": overlap_ev,
            "silence": silence_ev,
        }
        stage_timings_ms = {
            "vad_ms": round(vad_ms, 3),
            "noise_model_ms": round(noise_ms, 3),
            "quality_analysis_ms": round(quality_ms, 3),
            "overlap_ms": round(overlap_ms, 3),
            "silence_ms": round(silence_ms, 3),
        }
        return NonEmotionResult(
            noise=noise,
            quality=quality,
            overlap=overlap,
            silence=silence,
            evidence=evidence,
            latency_ms=(perf_counter() - started) * 1000.0,
            stage_timings_ms=stage_timings_ms,
            provider_name=self.name,
            provider_version=self.version,
        )

    def attach_to_evidence(
        self,
        evidence: InternalEvidence,
        result: NonEmotionResult,
    ) -> InternalEvidence:
        scores = dict(evidence.component_scores)
        scores["noise_presence"] = 1.0 if result.noise.present else 0.0
        scores["noise_confidence"] = float(result.noise.confidence or 0.0)
        scores["audio_quality_score"] = float(
            {"clear": 0.9, "slightly_impaired": 0.55, "severely_impaired": 0.2}.get(
                result.quality.quality.value if result.quality.quality else "clear",
                0.5,
            )
        )
        scores["speaker_overlap"] = 1.0 if result.overlap.present else 0.0
        scores["long_silence"] = 1.0 if result.silence.present else 0.0
        scores["non_emotion_latency_ms"] = float(result.latency_ms)
        vad = result.evidence.get("vad", {})
        return evidence.model_copy(
            update={
                "snr_db": float(vad.get("snr_db", evidence.snr_db)),
                "silence_ratio": float(vad.get("nonspeech_ratio", evidence.silence_ratio)),
                "longest_silence_seconds": float(
                    vad.get("longest_nonspeech_seconds", evidence.longest_silence_seconds)
                ),
                "non_emotion": result.evidence,
                "component_scores": scores,
            }
        )


def analyze_clip_non_emotion(
    clip: AudioClip,
    *,
    thresholds: NonEmotionThresholds | None = None,
) -> NonEmotionResult:
    return NonEmotionAnalyzer(thresholds=thresholds).analyze(clip)
