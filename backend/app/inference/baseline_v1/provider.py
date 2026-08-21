"""Baseline V1 InferenceProvider — deterministic acoustics + rigorous non-emotion heads."""

from __future__ import annotations

from time import perf_counter, process_time
from typing import Any

from app.audio.models import AudioClip
from app.config.settings import Settings, get_settings
from app.domain.schema import PredictionResult
from app.features.acoustic import FeatureConfig
from app.inference.baseline_v1.emotion import BaselineEmotionComponent
from app.inference.baseline_v1.features import BaselineFeatureExtractor
from app.inference.baseline_v1.thresholds import BaselineThresholds
from app.inference.evidence import InternalEvidence
from app.inference.fusion import CalibrationConfig, FusionEngine
from app.inference.fusion.aggregation import EmotionSegment, aggregate_emotion_segments
from app.inference.non_emotion.pipeline import NonEmotionAnalyzer
from app.inference.non_emotion.thresholds import NonEmotionThresholds
from app.inference.speakers.pipeline import SpeakerAwareAnalyzer, SpeakerPipelineConfig
from app.inference.speakers.segment_emotion import filter_timed_rows_to_speaker
from app.instrumentation.timing import PipelineTimings


def non_emotion_thresholds_from_baseline(thr: BaselineThresholds) -> NonEmotionThresholds:
    """Bridge legacy baseline knobs into the rigorous non-emotion threshold set."""
    # Start from improved non-emotion defaults; overlay only legacy-compatible knobs.
    return NonEmotionThresholds(
        noise_floor_snr_present_db=thr.noise_snr_present_db,
        noise_flatness_nonspeech=thr.noise_flatness_present,
        noise_severity_high_snr_db=thr.noise_severity_high_snr_db,
        noise_severity_medium_snr_db=thr.noise_severity_medium_snr_db,
        noise_unspecified_label=thr.noise_type_default
        if thr.noise_type_default
        else "unspecified background noise",
        quality_clipping_slight=thr.quality_clipping_slight,
        quality_clipping_severe=thr.quality_clipping_severe,
        quality_low_rms=thr.quality_low_rms,
        quality_discontinuity_slight=thr.quality_discontinuity_slight,
        quality_discontinuity_severe=thr.quality_discontinuity_severe,
        # Prefer telephony-safe muffling default over legacy 0.28 (ordinary call BW)
        quality_bandwidth_ratio_muffled=min(0.12, thr.quality_bandwidth_ratio_muffled),
        overlap_min_active_ratio=thr.overlap_min_active_ratio,
        # Silence: respect baseline absolute; production BaselineThresholds default is 4.0s
        silence_absolute_seconds=float(thr.long_silence_seconds),
        silence_conversational_pause_seconds=min(
            2.0, max(0.15, float(thr.long_silence_seconds) * 0.5)
        ),
        silence_min_call_seconds=max(6.0, float(thr.long_silence_seconds) * 1.5),
        event_enabled=True,
        event_engine="heuristic",
    )


class BaselineV1Provider:
    """
    Intentionally NOT the final model.

    Non-emotion heads use NonEmotionAnalyzer. Emotion uses FusionEngine over
    prosody plus any attached linguistic / acoustic-SER evidence.
    Absolute loudness is never treated as anger/distress.
    """

    name = "baseline_v1"
    version = "1.5.0"

    def __init__(
        self,
        *,
        thresholds: BaselineThresholds | None = None,
        feature_config: FeatureConfig | None = None,
        non_emotion: NonEmotionAnalyzer | None = None,
        calibration: CalibrationConfig | None = None,
        fusion: FusionEngine | None = None,
        settings: Settings | None = None,
        linguistic_provider: Any | None = None,
        acoustic_ser_provider: Any | None = None,
        attach_linguistic: bool | None = None,
        attach_acoustic_ser: bool | None = None,
        strict_models: bool | None = None,
        speaker_analyzer: SpeakerAwareAnalyzer | None = None,
        speaker_enabled: bool | None = None,
    ) -> None:
        self.settings = settings
        self.thresholds = thresholds or BaselineThresholds()
        self.feature_config = feature_config
        self.feature_extractor = BaselineFeatureExtractor(feature_config)
        self.emotion = BaselineEmotionComponent(self.thresholds)
        cfg = settings or get_settings()
        if non_emotion is not None:
            self.non_emotion = non_emotion
        elif settings is not None:
            self.non_emotion = NonEmotionAnalyzer(
                thresholds=settings.non_emotion_thresholds(),
                feature_config=feature_config,
            )
        else:
            self.non_emotion = NonEmotionAnalyzer(
                thresholds=non_emotion_thresholds_from_baseline(self.thresholds),
                feature_config=feature_config,
            )
        self.fusion = fusion or FusionEngine(calibration or CalibrationConfig())
        self._linguistic = linguistic_provider
        self._acoustic_ser = acoustic_ser_provider
        self._speaker_analyzer = speaker_analyzer
        self.attach_linguistic = (
            cfg.linguistic_enabled if attach_linguistic is None else attach_linguistic
        )
        self.attach_acoustic_ser = (
            cfg.acoustic_ser_enabled if attach_acoustic_ser is None else attach_acoustic_ser
        )
        self.strict_models = (
            bool(cfg.strict_models) if strict_models is None else bool(strict_models)
        )
        self.speaker_enabled = (
            bool(cfg.speaker_analysis_enabled) if speaker_enabled is None else bool(speaker_enabled)
        )

    def analyze(
        self,
        clip: AudioClip,
        *,
        include_evidence: bool = False,
        timings: PipelineTimings | None = None,
    ) -> tuple[PredictionResult, InternalEvidence | None]:
        started = perf_counter()
        cpu0 = process_time()
        stage = timings if timings is not None else PipelineTimings()
        stage.audio_duration_seconds = clip.duration_seconds
        notes: list[str] = []

        t0 = perf_counter()
        evidence = self.feature_extractor.extract(clip)
        stage.features_ms = (perf_counter() - t0) * 1000.0
        evidence.provider_name = self.name
        evidence.provider_version = self.version

        if self.attach_linguistic:
            try:
                ling = self._get_linguistic()
                analysis = ling.analyze(clip)
            except Exception as exc:  # noqa: BLE001
                if self.strict_models:
                    raise RuntimeError(
                        f"Linguistic provider failed in strict mode: {exc}"
                    ) from exc
                notes.append(f"linguistic_failed:{type(exc).__name__}")
            else:
                evidence = ling.attach_to_evidence(evidence, analysis)
                stage.transcription_ms = float(analysis.transcript.latency_ms)
                stage.text_emotion_ms = float(analysis.emotion.latency_ms)
                if analysis.transcript.device and "cuda" in str(analysis.transcript.device).lower():
                    stage.device = "cuda"
                notes.append("linguistic_attached")
        else:
            notes.append("linguistic_skipped")

        if self.attach_acoustic_ser:
            try:
                ser = self._get_acoustic_ser()
                ser_result = ser.analyze(clip)
            except Exception as exc:  # noqa: BLE001
                if self.strict_models:
                    raise RuntimeError(
                        f"Acoustic SER failed in strict mode: {exc}"
                    ) from exc
                notes.append(f"acoustic_ser_failed:{type(exc).__name__}")
            else:
                if self.strict_models and ser_result.fallback:
                    raise RuntimeError(
                        "Acoustic SER returned fallback evidence in strict mode: "
                        f"{ser_result.fallback_reason or 'unknown'}"
                    )
                evidence = ser.attach_to_evidence(evidence, ser_result)
                stage.acoustic_ser_ms = float(ser_result.latency_ms)
                if ser_result.device and "cuda" in str(ser_result.device).lower():
                    stage.device = "cuda"
                notes.append(
                    "acoustic_ser_fallback" if ser_result.fallback else "acoustic_ser_attached"
                )
        else:
            notes.append("acoustic_ser_skipped")

        scene = self.non_emotion.analyze(clip)
        evidence = self.non_emotion.attach_to_evidence(evidence, scene)
        stage.non_emotion_ms = float(scene.latency_ms)
        stages = scene.stage_timings_ms or {}
        stage.vad_ms = stages.get("vad_ms")
        stage.noise_model_ms = stages.get("noise_model_ms")
        stage.quality_analysis_ms = stages.get("quality_analysis_ms")
        stage.overlap_ms = stages.get("overlap_ms")
        stage.silence_ms = stages.get("silence_ms")
        # Keep noise_model as noise-only; VAD reported separately for benchmarks.

        t0 = perf_counter()
        prosody_emotion = self.emotion.predict(clip, evidence)
        stage.prosody_emotion_ms = (perf_counter() - t0) * 1000.0

        speaker_ms = None
        if self.speaker_enabled:
            t0 = perf_counter()
            try:
                evidence = self._attach_speaker_analysis(
                    clip, evidence, clip_emotion_probs=prosody_emotion.distribution or {}
                )
                notes.append("speaker_analysis_attached")
            except Exception as exc:  # noqa: BLE001
                if self.strict_models:
                    raise RuntimeError(f"Speaker analysis failed in strict mode: {exc}") from exc
                notes.append(f"speaker_analysis_failed:{type(exc).__name__}")
            speaker_ms = (perf_counter() - t0) * 1000.0
        else:
            notes.append("speaker_analysis_skipped")

        t0 = perf_counter()
        result, evidence = self.fusion.fuse(
            emotion=prosody_emotion,
            noise=scene.noise,
            quality=scene.quality,
            overlap=scene.overlap,
            silence=scene.silence,
            evidence=evidence,
        )
        stage.fusion_ms = (perf_counter() - t0) * 1000.0

        evidence.runtime_ms = (perf_counter() - started) * 1000.0
        stage.total_ms = float(evidence.runtime_ms)
        stage.process_cpu_ms = (process_time() - cpu0) * 1000.0
        stage.notes = notes
        if speaker_ms is not None:
            stage.speaker_analysis_ms = float(speaker_ms)
        stage.finalize()
        evidence.timings = stage.to_dict()

        return result, evidence if include_evidence else None

    def _attach_speaker_analysis(
        self,
        clip: AudioClip,
        evidence: InternalEvidence,
        *,
        clip_emotion_probs: dict[str, float],
    ) -> InternalEvidence:
        analyzer = self._get_speaker_analyzer()
        sa = analyzer.analyze(
            clip,
            clip_emotion_probs=clip_emotion_probs,
            transcript_segments=evidence.transcript_segments,
        )
        debug = sa.to_debug_dict()
        cfg = self._settings()
        debug["aggregation"] = {
            "role_uncertainty_confidence_factor": cfg.speaker_role_uncertainty_confidence_factor,
        }

        customer_id = sa.roles.customer_speaker_id
        ser = evidence.acoustic_ser if isinstance(evidence.acoustic_ser, dict) else {}
        ser_segments = ser.get("segments") if isinstance(ser, dict) else None
        if isinstance(ser_segments, list) and customer_id:
            kept = filter_timed_rows_to_speaker(
                [s for s in ser_segments if isinstance(s, dict)],
                sa.segments,
                speaker_id=customer_id,
            )
            if kept:
                segs = [
                    EmotionSegment(
                        start_seconds=float(s.get("start_seconds", 0.0)),
                        end_seconds=float(s.get("end_seconds", 0.0)),
                        probabilities=s.get("probabilities") or {},
                        score=float(s.get("score") or 0.0),
                        uncertainty=float(s.get("uncertainty") or 0.0),
                    )
                    for s in kept
                ]
                agg = aggregate_emotion_segments(segs)
                debug["customer_acoustic_ser"] = {
                    "probabilities": agg.probabilities,
                    "n_segments": len(kept),
                    "provider_confidence": float(
                        max(agg.probabilities.values()) if agg.probabilities else 0.0
                    ),
                }
            else:
                debug["customer_acoustic_ser"] = {
                    "probabilities": None,
                    "n_segments": 0,
                    "note": "no_ser_overlap_with_customer",
                }

        if customer_id:
            cust_segs = [s for s in sa.segments if s.speaker_id == customer_id]
            texts = [
                s.transcript.strip()
                for s in cust_segs
                if (s.transcript or "").strip()
            ]
            customer_text = " ".join(texts).strip()
            ling = (
                evidence.linguistic_emotion
                if isinstance(evidence.linguistic_emotion, dict)
                else {}
            )
            cust_probs = None
            cust_note = "no_customer_text"
            cust_debug: dict = {}
            if customer_text:
                cust_probs, cust_note, cust_debug = self._customer_text_emotion(
                    customer_text,
                    ling,
                    customer_segments=cust_segs,
                    transcript_text=str(evidence.transcript_text or ""),
                    transcript_segments=evidence.transcript_segments,
                )
            elif ling.get("probabilities"):
                # Fall back to whole-call linguistic with explicit note
                cust_probs = ling.get("probabilities")
                cust_note = "whole_call_linguistic_fallback"
            debug["customer_linguistic"] = {
                "text": customer_text,
                "probabilities": cust_probs,
                "note": cust_note,
                "segment_debug": cust_debug,
                "speech_seconds": float(
                    (sa.customer_emotion or {}).get("speech_seconds") or 0.0
                ),
            }

        scores = dict(evidence.component_scores)
        scores["speaker_role_confidence"] = float(sa.roles.role_confidence)
        scores["speaker_role_uncertain"] = 1.0 if sa.roles.uncertain else 0.0
        if sa.customer_emotion.get("available"):
            for tone, mass in (sa.customer_emotion.get("probabilities") or {}).items():
                scores[f"customer_emotion_{tone}"] = float(mass)

        return evidence.model_copy(
            update={
                "speaker_analysis": debug,
                "component_scores": scores,
            }
        )

    def _customer_text_emotion(
        self,
        customer_text: str,
        clip_linguistic: dict,
        *,
        customer_segments: list | None = None,
        transcript_text: str = "",
        transcript_segments: list | None = None,
    ) -> tuple[dict | None, str, dict]:
        """Score customer transcript when linguistic pathway is available."""
        text = (customer_text or "").strip()
        if not text:
            return None, "empty_customer_text", {}
        if not self.attach_linguistic:
            probs = clip_linguistic.get("probabilities") if clip_linguistic else None
            return (
                (probs if isinstance(probs, dict) else None),
                "linguistic_disabled_clip_fallback",
                {},
            )
        try:
            ling = self._get_linguistic()
            cfg = getattr(ling, "text_emotion_config", None)
            use_segments = bool(getattr(cfg, "segment_aggregation", True))
            full_text = (transcript_text or "").strip() or str(
                (clip_linguistic or {}).get("text_used") or ""
            ).strip()
            sparse_customer = len(text.split()) < 14 and len(customer_segments or []) <= 2
            if use_segments:
                from app.inference.linguistic.segment_emotion import (
                    analyze_text_spans,
                    spans_from_plain_text,
                    spans_from_speaker_segments,
                    spans_from_transcript_segments,
                )

                spans = spans_from_speaker_segments(customer_segments or [])
                note = "customer_segment_text_emotion"
                # Sparse / likely mis-attributed customer text: fall back to
                # whole-call segment aggregation so short positive sections vote.
                if sparse_customer and full_text and len(full_text.split()) >= 20:
                    whole = spans_from_transcript_segments(transcript_segments or [])
                    if len(whole) < 2:
                        whole = spans_from_plain_text(full_text)
                    if len(whole) >= 2:
                        spans = whole
                        note = "sparse_customer_whole_call_segment_emotion"
                elif len(spans) < 2:
                    spans = spans_from_plain_text(text)
                if len(spans) >= 2:
                    analysis, debug = analyze_text_spans(
                        ling.text_emotion,  # type: ignore[attr-defined]
                        spans,
                        calibration=getattr(ling, "calibration", None),
                    )
                    probs = getattr(analysis, "probabilities", None)
                    if isinstance(probs, dict) and probs:
                        return (
                            {str(k): float(v) for k, v in probs.items()},
                            note,
                            debug,
                        )
            # Whole-customer-text fallback
            analysis = ling.text_emotion.analyze_text(text)  # type: ignore[attr-defined]
            probs = getattr(analysis, "probabilities", None)
            if probs is None and hasattr(analysis, "model_dump"):
                probs = (analysis.model_dump() or {}).get("probabilities")
            if isinstance(probs, dict) and probs:
                return (
                    {str(k): float(v) for k, v in probs.items()},
                    "customer_text_emotion",
                    {"mode": "whole_customer_text"},
                )
        except Exception:  # noqa: BLE001
            pass
        # Fallback: clip-level linguistic distribution
        probs = clip_linguistic.get("probabilities") if clip_linguistic else None
        return (
            (probs if isinstance(probs, dict) else None),
            "clip_linguistic_fallback",
            {},
        )

    def _settings(self) -> Settings:
        return self.settings or get_settings()

    def _get_speaker_analyzer(self) -> SpeakerAwareAnalyzer:
        if self._speaker_analyzer is None:
            cfg = self._settings()
            pipeline_cfg: SpeakerPipelineConfig = cfg.speaker_pipeline_config()
            self._speaker_analyzer = SpeakerAwareAnalyzer(pipeline_cfg)
        return self._speaker_analyzer

    def _get_linguistic(self):
        if self._linguistic is None:
            from app.inference.linguistic.provider import LinguisticAnalysisProvider

            cfg = self._settings()
            self._linguistic = LinguisticAnalysisProvider(
                transcription_config=cfg.transcription_config(),
                text_emotion_config=cfg.text_emotion_config(),
            )
        return self._linguistic

    def _get_acoustic_ser(self):
        if self._acoustic_ser is None:
            from app.audio.segment import SegmentConfig
            from app.inference.acoustic_ser.provider import AcousticSerProvider

            cfg = self._settings()
            ser_cfg = cfg.acoustic_ser_config()
            self._acoustic_ser = AcousticSerProvider(
                config=ser_cfg,
                segment_config=SegmentConfig(
                    enabled=True,
                    max_duration_seconds=min(
                        cfg.segment_max_duration_seconds,
                        ser_cfg.max_segment_seconds,
                    ),
                    hop_seconds=min(cfg.segment_hop_seconds, ser_cfg.max_segment_seconds / 2.0),
                    min_duration_seconds=cfg.segment_min_duration_seconds,
                    boundary_guard_seconds=cfg.segment_boundary_guard_seconds,
                ),
                strict=self.strict_models,
            )
        return self._acoustic_ser
