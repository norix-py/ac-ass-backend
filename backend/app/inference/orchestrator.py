"""High-level orchestration: load audio → provider → canonical result."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from app.audio.ingest import load_audio_clip
from app.audio.models import AudioClip
from app.config.settings import Settings, get_settings
from app.domain.schema import PredictionResult
from app.inference.baseline_v1.provider import BaselineV1Provider
from app.inference.baseline_v1.thresholds import BaselineThresholds
from app.inference.evidence import InternalEvidence
from app.inference.interfaces import InferenceProvider
from app.inference.linguistic.provider import LinguisticAnalysisProvider
from app.inference.acoustic_ser.provider import AcousticSerProvider


def build_baseline_v1_provider(settings: Settings | None = None) -> BaselineV1Provider:
    from app.inference.fusion import FusionEngine
    from app.inference.non_emotion.pipeline import NonEmotionAnalyzer

    settings = settings or get_settings()
    _configure_cpu_threads(settings)
    return BaselineV1Provider(
        thresholds=baseline_thresholds_from_settings(settings),
        feature_config=settings.feature_config(),
        non_emotion=NonEmotionAnalyzer(
            thresholds=settings.non_emotion_thresholds(),
            feature_config=settings.feature_config(),
        ),
        fusion=FusionEngine(settings.calibration_config()),
        settings=settings,
    )


def _configure_cpu_threads(settings: Settings) -> None:
    """Optional CPU thread cap for reproducible/self-hosted throughput."""
    n = int(settings.inference_cpu_threads or 0)
    if n <= 0:
        return
    import os

    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(n))
    try:
        import torch

        torch.set_num_threads(n)
    except Exception:  # noqa: BLE001
        pass


# Cached production providers — avoid reloading models per clip when optional heads are on.
_PROVIDER_CACHE: dict[str, InferenceProvider] = {}


def get_default_provider(settings: Settings | None = None) -> InferenceProvider:
    settings = settings or get_settings()
    key = (
        f"{settings.inference_provider}|"
        f"ling={settings.linguistic_enabled}|"
        f"ser={settings.acoustic_ser_enabled}|"
        f"tw={settings.transcription_model_size}|"
        f"ser_model={settings.acoustic_ser_model}"
    )
    cached = _PROVIDER_CACHE.get(key)
    if cached is not None:
        return cached
    provider = build_baseline_v1_provider(settings)
    _PROVIDER_CACHE[key] = provider
    return provider


def clear_provider_cache() -> None:
    _PROVIDER_CACHE.clear()


def baseline_thresholds_from_settings(settings: Settings) -> BaselineThresholds:
    return BaselineThresholds(
        noise_snr_present_db=settings.baseline_noise_snr_present_db,
        noise_flatness_present=settings.baseline_noise_flatness_present,
        noise_severity_high_snr_db=settings.baseline_noise_severity_high_snr_db,
        noise_severity_medium_snr_db=settings.baseline_noise_severity_medium_snr_db,
        noise_type_default=settings.baseline_noise_type_default,
        quality_clipping_slight=settings.baseline_quality_clipping_slight,
        quality_clipping_severe=settings.baseline_quality_clipping_severe,
        quality_low_rms=settings.baseline_quality_low_rms,
        quality_bandwidth_ratio_muffled=settings.baseline_quality_bandwidth_ratio_muffled,
        quality_discontinuity_slight=settings.baseline_quality_discontinuity_slight,
        quality_discontinuity_severe=settings.baseline_quality_discontinuity_severe,
        long_silence_seconds=settings.baseline_long_silence_seconds,
        silence_frame_rms=settings.feature_silence_rms_threshold,
        overlap_score_threshold=settings.baseline_overlap_score_threshold,
        overlap_min_active_ratio=settings.baseline_overlap_min_active_ratio,
        intensity_medium_score=settings.baseline_intensity_medium_score,
        intensity_high_score=settings.baseline_intensity_high_score,
        tone_non_neutral_score=settings.baseline_tone_non_neutral_score,
        prosody_energy_cv_cue=settings.baseline_prosody_energy_cv_cue,
        prosody_pitch_cv_cue=settings.baseline_prosody_pitch_cv_cue,
        prosody_zcr_cv_cue=settings.baseline_prosody_zcr_cv_cue,
        prosody_speaking_rate_cue=settings.baseline_prosody_speaking_rate_cue,
    )


def build_linguistic_provider(settings: Settings | None = None) -> LinguisticAnalysisProvider:
    """Build the local transcription + text-emotion provider (not fused into final tone yet)."""
    from app.inference.linguistic.provider import LinguisticAnalysisProvider

    settings = settings or get_settings()
    return LinguisticAnalysisProvider(
        transcription_config=settings.transcription_config(),
        text_emotion_config=settings.text_emotion_config(),
    )


def build_acoustic_ser_provider(settings: Settings | None = None) -> AcousticSerProvider:
    """Build pretrained acoustic SER provider (not fused into final tone yet)."""
    from app.audio.segment import SegmentConfig
    from app.inference.acoustic_ser.provider import AcousticSerProvider

    settings = settings or get_settings()
    cfg = settings.acoustic_ser_config()
    return AcousticSerProvider(
        config=cfg,
        segment_config=SegmentConfig(
            enabled=True,
            max_duration_seconds=min(
                settings.segment_max_duration_seconds,
                cfg.max_segment_seconds,
            ),
            hop_seconds=min(settings.segment_hop_seconds, cfg.max_segment_seconds / 2.0),
            min_duration_seconds=settings.segment_min_duration_seconds,
            boundary_guard_seconds=settings.segment_boundary_guard_seconds,
        ),
    )


def run_linguistic_on_path(
    path: Path | str,
    *,
    settings: Settings | None = None,
    provider: LinguisticAnalysisProvider | None = None,
) -> dict[str, Any]:
    """
    Run linguistic analysis only. Returns transcript + probability-like emotion evidence.
    Does not produce/finalize the canonical PredictionResult fusion.
    """
    from app.inference.linguistic.provider import LinguisticAnalysisProvider

    settings = settings or get_settings()
    provider = provider or build_linguistic_provider(settings)
    path = Path(path)
    clip = load_audio_clip(path, settings=settings)
    analysis = provider.analyze(clip)
    return {
        "name": clip.original_filename,
        "linguistic": analysis.to_debug_dict(),
        "meta": {
            "provider": provider.name,
            "provider_version": provider.version,
            "duration_seconds": clip.duration_seconds,
            "transcription_latency_ms": analysis.transcript.latency_ms,
            "text_emotion_latency_ms": analysis.emotion.latency_ms,
            "total_latency_ms": analysis.total_latency_ms,
            "fusion": "not_applied",
        },
    }


def run_acoustic_ser_on_path(
    path: Path | str,
    *,
    settings: Settings | None = None,
    provider: AcousticSerProvider | None = None,
) -> dict[str, Any]:
    """Run acoustic SER only. Returns mapped segment/aggregate evidence — no final fusion."""
    settings = settings or get_settings()
    provider = provider or build_acoustic_ser_provider(settings)
    path = Path(path)
    clip = load_audio_clip(path, settings=settings)
    result = provider.analyze(clip)
    debug = result.to_debug_dict()
    # Never expose native_top_label on the wire payload.
    for seg in debug.get("segments", []):
        seg.pop("native_top_label", None)
    return {
        "name": clip.original_filename,
        "acoustic_ser": debug,
        "meta": {
            "provider": provider.name,
            "provider_version": provider.version,
            "duration_seconds": clip.duration_seconds,
            "latency_ms": result.latency_ms,
            "fallback": result.fallback,
            "fusion": "not_applied",
        },
    }


def run_inference_on_path(
    path: Path | str,
    *,
    settings: Settings | None = None,
    provider: InferenceProvider | None = None,
    include_evidence: bool = False,
) -> dict[str, Any]:
    """
    Analyze one audio file.

    External payload always includes the canonical prediction.
    Evidence is included only when include_evidence=True (debug / experiments).
    """
    from app.instrumentation.timing import PipelineTimings

    settings = settings or get_settings()
    provider = provider or get_default_provider(settings)
    path = Path(path)
    wall_started = perf_counter()
    clip = load_audio_clip(path, settings=settings)
    timings = PipelineTimings(
        audio_duration_seconds=clip.duration_seconds,
        decode_ms=float(getattr(clip, "decode_ms", 0.0) or 0.0),
    )
    result, evidence = _analyze_with_timings(
        provider,
        clip,
        include_evidence=include_evidence,
        timings=timings,
    )
    wall_ms = (perf_counter() - wall_started) * 1000.0
    timings.total_ms = wall_ms
    timings.finalize()
    return format_inference_output(
        result,
        evidence=evidence,
        original_filename=clip.original_filename,
        duration_seconds=clip.duration_seconds,
        wall_ms=wall_ms,
        include_evidence=include_evidence,
        provider_name=provider.name,
        provider_version=provider.version,
        timings=timings,
        settings=settings,
    )


def run_inference_on_clip(
    clip: AudioClip,
    *,
    provider: InferenceProvider | None = None,
    settings: Settings | None = None,
    include_evidence: bool = False,
) -> dict[str, Any]:
    from app.instrumentation.timing import PipelineTimings

    settings = settings or get_settings()
    provider = provider or get_default_provider(settings)
    wall_started = perf_counter()
    timings = PipelineTimings(
        audio_duration_seconds=clip.duration_seconds,
        decode_ms=float(getattr(clip, "decode_ms", 0.0) or 0.0),
    )
    result, evidence = _analyze_with_timings(
        provider,
        clip,
        include_evidence=include_evidence,
        timings=timings,
    )
    wall_ms = (perf_counter() - wall_started) * 1000.0
    timings.total_ms = wall_ms
    timings.finalize()
    return format_inference_output(
        result,
        evidence=evidence,
        original_filename=clip.original_filename,
        duration_seconds=clip.duration_seconds,
        wall_ms=wall_ms,
        include_evidence=include_evidence,
        provider_name=provider.name,
        provider_version=provider.version,
        timings=timings,
        settings=settings,
    )


def _analyze_with_timings(
    provider: InferenceProvider,
    clip: AudioClip,
    *,
    include_evidence: bool,
    timings: Any,
) -> tuple[PredictionResult, InternalEvidence | None]:
    try:
        return provider.analyze(clip, include_evidence=include_evidence, timings=timings)  # type: ignore[call-arg]
    except TypeError:
        return provider.analyze(clip, include_evidence=include_evidence)


def format_inference_output(
    result: PredictionResult,
    *,
    evidence: InternalEvidence | None,
    original_filename: str,
    duration_seconds: float,
    wall_ms: float,
    include_evidence: bool,
    provider_name: str,
    provider_version: str,
    timings: Any | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    from app.instrumentation.cost import cost_from_measurement

    settings = settings or get_settings()
    rtf = (wall_ms / 1000.0) / max(duration_seconds, 1e-9)
    payload: dict[str, Any] = {
        "name": original_filename,
        "result": result.to_contract_dict(),
        "meta": {
            "provider": provider_name,
            "provider_version": provider_version,
            "duration_seconds": duration_seconds,
            "runtime_ms": round(wall_ms, 3),
            "ms_per_audio_minute": round(
                wall_ms / max(duration_seconds / 60.0, 1e-9),
                3,
            ),
            "real_time_factor": round(rtf, 6),
        },
    }
    if timings is not None:
        timing_dict = timings.to_dict() if hasattr(timings, "to_dict") else dict(timings)
        # Prefer end-to-end wall including decode for RTF/cost claims.
        timing_dict["total_ms"] = round(wall_ms, 3)
        timing_dict["real_time_factor"] = round(rtf, 6)
        timing_dict["ms_per_audio_minute"] = round(
            wall_ms / max(duration_seconds / 60.0, 1e-9),
            3,
        )
        payload["meta"]["timings"] = timing_dict
        used_gpu = str(timing_dict.get("device") or "cpu").lower().startswith("cuda")
        cost = cost_from_measurement(
            wall_ms=wall_ms,
            audio_duration_seconds=duration_seconds,
            assumptions=settings.cost_assumptions(),
            used_gpu=used_gpu,
            ceiling=settings.cost_ceiling_usd_per_audio_minute,
        )
        payload["meta"]["cost"] = cost.to_dict()
        payload["meta"]["cost_assumptions"] = settings.cost_assumptions().to_dict()
    if include_evidence and evidence is not None:
        payload["evidence"] = evidence.to_debug_dict()
    return payload
