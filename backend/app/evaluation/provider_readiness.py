"""Eager readiness probes for A/B/C/D experiment providers.

Experiments B/C/D must not silently degrade to the deterministic baseline when
required models are missing, stubbed, or fail to load.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from app.config.settings import Settings


@dataclass
class ProviderProbeResult:
    name: str
    requested: bool
    loaded: bool
    failed: bool
    is_stub: bool
    model_identifiers: dict[str, Any] = field(default_factory=dict)
    configuration: dict[str, Any] = field(default_factory=dict)
    latency_ms: float | None = None
    error: str | None = None
    fallbacks_used: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "requested": self.requested,
            "loaded": self.loaded,
            "failed": self.failed,
            "is_stub": self.is_stub,
            "model_identifiers": self.model_identifiers,
            "configuration": self.configuration,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "fallbacks_used": list(self.fallbacks_used),
        }


@dataclass
class ExperimentReadiness:
    status: str  # ready | unavailable
    providers_requested: list[str]
    providers_loaded: list[str]
    providers_failed: list[str]
    fallbacks_used: list[str]
    model_identifiers: dict[str, Any]
    configuration: dict[str, Any]
    per_provider_latency_ms: dict[str, float | None]
    probes: list[ProviderProbeResult]
    error: str | None = None

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ready": self.ready,
            "providers_requested": list(self.providers_requested),
            "providers_loaded": list(self.providers_loaded),
            "providers_failed": list(self.providers_failed),
            "fallbacks_used": list(self.fallbacks_used),
            "model_identifiers": dict(self.model_identifiers),
            "configuration": dict(self.configuration),
            "per_provider_latency_ms": dict(self.per_provider_latency_ms),
            "probes": [p.to_dict() for p in self.probes],
            "error": self.error,
        }


class ExperimentUnavailableError(RuntimeError):
    """Raised when a B/C/D experiment cannot load its required real providers."""

    def __init__(self, message: str, *, readiness: ExperimentReadiness) -> None:
        super().__init__(message)
        self.readiness = readiness


def _stub_name(engine_name: str) -> bool:
    return "stub" in engine_name.lower()


def probe_prosody_baseline() -> ProviderProbeResult:
    return ProviderProbeResult(
        name="prosody_baseline",
        requested=True,
        loaded=True,
        failed=False,
        is_stub=False,
        model_identifiers={"component": "BaselineEmotionComponent"},
        configuration={"path": "deterministic_acoustic"},
        latency_ms=0.0,
    )


def probe_non_emotion() -> ProviderProbeResult:
    return ProviderProbeResult(
        name="non_emotion",
        requested=True,
        loaded=True,
        failed=False,
        is_stub=False,
        model_identifiers={"component": "NonEmotionAnalyzer"},
        configuration={"path": "deterministic"},
        latency_ms=0.0,
    )


def probe_acoustic_ser(settings: Settings) -> ProviderProbeResult:
    from app.inference.orchestrator import build_acoustic_ser_provider

    cfg = settings.acoustic_ser_config()
    configuration = {
        "enabled": cfg.enabled,
        "engine": cfg.engine,
        "model_name": cfg.model_name,
        "device": cfg.device,
        "mapping_preset": cfg.mapping_preset,
    }
    started = perf_counter()
    try:
        if not cfg.enabled or cfg.engine.lower().strip() in {"stub", "none", "off"}:
            return ProviderProbeResult(
                name="acoustic_ser",
                requested=True,
                loaded=False,
                failed=True,
                is_stub=True,
                model_identifiers={"engine": cfg.engine, "model_name": cfg.model_name},
                configuration=configuration,
                latency_ms=(perf_counter() - started) * 1000.0,
                error=(
                    "Acoustic SER required but engine is stub/disabled. "
                    "System B/D must load a real SER model, not the stub fallback."
                ),
                fallbacks_used=["stub_acoustic_ser"],
            )
        provider = build_acoustic_ser_provider(settings)
        engine = provider.engine
        # Force weight load when the transformers engine is used.
        load = getattr(engine, "_load", None)
        if callable(load):
            load()
        engine_name = getattr(engine, "name", type(engine).__name__)
        if _stub_name(str(engine_name)):
            return ProviderProbeResult(
                name="acoustic_ser",
                requested=True,
                loaded=False,
                failed=True,
                is_stub=True,
                model_identifiers={"engine": engine_name, "model_name": cfg.model_name},
                configuration=configuration,
                latency_ms=(perf_counter() - started) * 1000.0,
                error="Acoustic SER resolved to a stub engine; refusing to count as System B/D.",
                fallbacks_used=[str(engine_name)],
            )
        return ProviderProbeResult(
            name="acoustic_ser",
            requested=True,
            loaded=True,
            failed=False,
            is_stub=False,
            model_identifiers={
                "engine": engine_name,
                "model_name": cfg.model_name,
                "device": getattr(engine, "device", cfg.device),
            },
            configuration=configuration,
            latency_ms=(perf_counter() - started) * 1000.0,
        )
    except Exception as exc:  # noqa: BLE001
        return ProviderProbeResult(
            name="acoustic_ser",
            requested=True,
            loaded=False,
            failed=True,
            is_stub=False,
            model_identifiers={"model_name": cfg.model_name, "engine": cfg.engine},
            configuration=configuration,
            latency_ms=(perf_counter() - started) * 1000.0,
            error=str(exc),
            fallbacks_used=["load_failed"],
        )


def probe_linguistic(settings: Settings) -> list[ProviderProbeResult]:
    from app.inference.orchestrator import build_linguistic_provider

    tcfg = settings.transcription_config()
    ecfg = settings.text_emotion_config()
    results: list[ProviderProbeResult] = []

    # Transcription
    started = perf_counter()
    t_configuration = {
        "enabled": tcfg.enabled,
        "engine": tcfg.engine,
        "model_size": tcfg.model_size,
        "device": tcfg.device,
    }
    try:
        if not tcfg.enabled or tcfg.engine.lower().strip() in {"stub", "none", "off"}:
            results.append(
                ProviderProbeResult(
                    name="transcription",
                    requested=True,
                    loaded=False,
                    failed=True,
                    is_stub=True,
                    model_identifiers={"engine": tcfg.engine, "model_size": tcfg.model_size},
                    configuration=t_configuration,
                    latency_ms=(perf_counter() - started) * 1000.0,
                    error=(
                        "Transcription required but engine is stub/disabled. "
                        "System C/D must load a real ASR model."
                    ),
                    fallbacks_used=["stub_transcription"],
                )
            )
        else:
            ling = build_linguistic_provider(settings)
            asr = ling.transcription
            load = getattr(asr, "_load_model", None)
            if callable(load):
                load()
            engine_name = getattr(asr, "name", type(asr).__name__)
            if _stub_name(str(engine_name)):
                results.append(
                    ProviderProbeResult(
                        name="transcription",
                        requested=True,
                        loaded=False,
                        failed=True,
                        is_stub=True,
                        model_identifiers={
                            "engine": engine_name,
                            "model_size": tcfg.model_size,
                        },
                        configuration=t_configuration,
                        latency_ms=(perf_counter() - started) * 1000.0,
                        error="Transcription resolved to a stub; refusing to count as System C/D.",
                        fallbacks_used=[str(engine_name)],
                    )
                )
            else:
                results.append(
                    ProviderProbeResult(
                        name="transcription",
                        requested=True,
                        loaded=True,
                        failed=False,
                        is_stub=False,
                        model_identifiers={
                            "engine": engine_name,
                            "model_size": tcfg.model_size,
                            "device": getattr(asr, "_resolved_device", tcfg.device),
                        },
                        configuration=t_configuration,
                        latency_ms=(perf_counter() - started) * 1000.0,
                    )
                )
    except Exception as exc:  # noqa: BLE001
        results.append(
            ProviderProbeResult(
                name="transcription",
                requested=True,
                loaded=False,
                failed=True,
                is_stub=False,
                model_identifiers={"engine": tcfg.engine, "model_size": tcfg.model_size},
                configuration=t_configuration,
                latency_ms=(perf_counter() - started) * 1000.0,
                error=str(exc),
                fallbacks_used=["load_failed"],
            )
        )

    # Text emotion
    started = perf_counter()
    e_configuration = {
        "enabled": ecfg.enabled,
        "engine": ecfg.engine,
        "model_name": ecfg.model_name,
        "device": ecfg.device,
        "mapping_preset": ecfg.mapping_preset,
    }
    try:
        if not ecfg.enabled or ecfg.engine.lower().strip() in {"stub", "none", "off"}:
            results.append(
                ProviderProbeResult(
                    name="text_emotion",
                    requested=True,
                    loaded=False,
                    failed=True,
                    is_stub=True,
                    model_identifiers={"engine": ecfg.engine, "model_name": ecfg.model_name},
                    configuration=e_configuration,
                    latency_ms=(perf_counter() - started) * 1000.0,
                    error=(
                        "Text emotion required but engine is stub/disabled. "
                        "System C/D must load a real text-emotion model."
                    ),
                    fallbacks_used=["stub_text_emotion"],
                )
            )
        else:
            # Reuse provider build if transcription already succeeded; else build fresh.
            ling = build_linguistic_provider(settings)
            te = ling.text_emotion
            load = getattr(te, "_load", None)
            if callable(load):
                load()
            engine_name = getattr(te, "name", type(te).__name__)
            if _stub_name(str(engine_name)):
                results.append(
                    ProviderProbeResult(
                        name="text_emotion",
                        requested=True,
                        loaded=False,
                        failed=True,
                        is_stub=True,
                        model_identifiers={
                            "engine": engine_name,
                            "model_name": ecfg.model_name,
                        },
                        configuration=e_configuration,
                        latency_ms=(perf_counter() - started) * 1000.0,
                        error="Text emotion resolved to a stub; refusing to count as System C/D.",
                        fallbacks_used=[str(engine_name)],
                    )
                )
            else:
                results.append(
                    ProviderProbeResult(
                        name="text_emotion",
                        requested=True,
                        loaded=True,
                        failed=False,
                        is_stub=False,
                        model_identifiers={
                            "engine": engine_name,
                            "model_name": ecfg.model_name,
                            "device": getattr(te, "_resolved_device", ecfg.device),
                        },
                        configuration=e_configuration,
                        latency_ms=(perf_counter() - started) * 1000.0,
                    )
                )
    except Exception as exc:  # noqa: BLE001
        results.append(
            ProviderProbeResult(
                name="text_emotion",
                requested=True,
                loaded=False,
                failed=True,
                is_stub=False,
                model_identifiers={"engine": ecfg.engine, "model_name": ecfg.model_name},
                configuration=e_configuration,
                latency_ms=(perf_counter() - started) * 1000.0,
                error=str(exc),
                fallbacks_used=["load_failed"],
            )
        )
    return results


def settings_for_experiment(
    settings: Settings,
    *,
    attach_linguistic: bool,
    attach_acoustic_ser: bool,
    strict_models: bool | None = None,
) -> Settings:
    """
    Clone settings so attach flags actually enable real engine configs.

    Production defaults keep linguistic/SER off (stub engines). Experiments that
    request those heads must flip the matching settings flags so
    ``transcription_config`` / ``acoustic_ser_config`` do not force stubs.
    """
    update: dict[str, Any] = {
        "linguistic_enabled": bool(attach_linguistic),
        "acoustic_ser_enabled": bool(attach_acoustic_ser),
    }
    if strict_models is not None:
        update["strict_models"] = bool(strict_models)
    return settings.model_copy(update=update)


def assess_experiment_readiness(
    *,
    letter: str,
    experiment_id: str,
    attach_linguistic: bool,
    attach_acoustic_ser: bool,
    settings: Settings,
) -> ExperimentReadiness:
    """Eagerly probe required providers for one A/B/C/D system."""
    probes: list[ProviderProbeResult] = [probe_prosody_baseline(), probe_non_emotion()]
    requested = ["prosody_baseline", "non_emotion"]

    if attach_acoustic_ser:
        requested.append("acoustic_ser")
        probes.append(probe_acoustic_ser(settings))
    if attach_linguistic:
        requested.extend(["transcription", "text_emotion"])
        probes.extend(probe_linguistic(settings))

    loaded = [p.name for p in probes if p.loaded and p.requested]
    failed = [p.name for p in probes if p.failed and p.requested]
    fallbacks: list[str] = []
    for p in probes:
        fallbacks.extend(p.fallbacks_used)

    model_identifiers: dict[str, Any] = {}
    configuration: dict[str, Any] = {
        "system": letter,
        "experiment_id": experiment_id,
        "attach_linguistic": attach_linguistic,
        "attach_acoustic_ser": attach_acoustic_ser,
        "linguistic_enabled_setting": settings.linguistic_enabled,
        "acoustic_ser_enabled_setting": settings.acoustic_ser_enabled,
    }
    latency: dict[str, float | None] = {}
    for p in probes:
        model_identifiers[p.name] = p.model_identifiers
        configuration[p.name] = p.configuration
        latency[p.name] = p.latency_ms

    # Required non-baseline probes must succeed without stubs.
    required_failed = [
        p
        for p in probes
        if p.name not in {"prosody_baseline", "non_emotion"} and p.requested and (p.failed or p.is_stub)
    ]
    if required_failed:
        errors = "; ".join(f"{p.name}: {p.error or 'failed'}" for p in required_failed)
        return ExperimentReadiness(
            status="unavailable",
            providers_requested=requested,
            providers_loaded=loaded,
            providers_failed=failed,
            fallbacks_used=fallbacks,
            model_identifiers=model_identifiers,
            configuration=configuration,
            per_provider_latency_ms=latency,
            probes=probes,
            error=errors,
        )

    return ExperimentReadiness(
        status="ready",
        providers_requested=requested,
        providers_loaded=loaded,
        providers_failed=failed,
        fallbacks_used=fallbacks,
        model_identifiers=model_identifiers,
        configuration=configuration,
        per_provider_latency_ms=latency,
        probes=probes,
        error=None,
    )
