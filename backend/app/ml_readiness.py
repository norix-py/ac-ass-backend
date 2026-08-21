"""Production ML readiness — System D provider gates (no secrets / no paths)."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from app.config.settings import Settings

logger = logging.getLogger("autoace.ml_readiness")

_lock = threading.Lock()
_snapshot: "MlReadinessSnapshot | None" = None


@dataclass
class MlReadinessSnapshot:
    """Safe-to-expose ML readiness for System D (and partial configs)."""

    status: str  # ready | unavailable | not_required | warming
    asr_ready: bool | None
    semantic_ready: bool | None
    acoustic_ser_ready: bool | None
    linguistic_required: bool
    acoustic_ser_required: bool
    fallback_detected: bool = False
    cold_start_load_ms: float | None = None
    model_ids: dict[str, str] = field(default_factory=dict)
    detail: str = ""
    probed_at_unix: float | None = None

    @property
    def ready(self) -> bool:
        if self.status == "not_required":
            return True
        return self.status == "ready"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ready": self.ready,
            "asr_ready": self.asr_ready,
            "semantic_ready": self.semantic_ready,
            "acoustic_ser_ready": self.acoustic_ser_ready,
            "linguistic_required": self.linguistic_required,
            "acoustic_ser_required": self.acoustic_ser_required,
            "fallback_detected": self.fallback_detected,
            "cold_start_load_ms": self.cold_start_load_ms,
            "model_ids": dict(self.model_ids),
            "detail": self.detail,
        }


def get_ml_readiness_snapshot() -> MlReadinessSnapshot | None:
    with _lock:
        return _snapshot


def set_ml_readiness_snapshot(snap: MlReadinessSnapshot) -> None:
    global _snapshot
    with _lock:
        _snapshot = snap


def assess_ml_readiness(settings: Settings) -> MlReadinessSnapshot:
    """Eagerly probe required System D providers. Never returns filesystem paths."""
    from time import time

    from app.evaluation.provider_readiness import (
        probe_acoustic_ser,
        probe_linguistic,
    )

    ling_req = bool(settings.linguistic_enabled)
    ser_req = bool(settings.acoustic_ser_enabled)
    if not ling_req and not ser_req:
        return MlReadinessSnapshot(
            status="not_required",
            asr_ready=None,
            semantic_ready=None,
            acoustic_ser_ready=None,
            linguistic_required=False,
            acoustic_ser_required=False,
            detail="linguistic and acoustic_ser disabled",
            probed_at_unix=time(),
        )

    started = perf_counter()
    asr_ready: bool | None = None
    semantic_ready: bool | None = None
    ser_ready: bool | None = None
    fallback = False
    model_ids: dict[str, str] = {}
    errors: list[str] = []

    if ling_req:
        probes = probe_linguistic(settings)
        by_name = {p.name: p for p in probes}
        t = by_name.get("transcription")
        e = by_name.get("text_emotion")
        asr_ready = bool(t and t.loaded and not t.failed and not t.is_stub)
        semantic_ready = bool(e and e.loaded and not e.failed and not e.is_stub)
        if t and t.fallbacks_used:
            fallback = True
        if e and e.fallbacks_used:
            fallback = True
        if t and t.model_identifiers:
            model_ids["asr"] = str(
                t.model_identifiers.get("model_size")
                or t.model_identifiers.get("engine")
                or "asr"
            )
        if e and e.model_identifiers:
            model_ids["semantic"] = str(
                e.model_identifiers.get("model_name")
                or e.model_identifiers.get("engine")
                or "semantic"
            )
        if not asr_ready:
            errors.append((t.error if t else None) or "asr_unavailable")
        if not semantic_ready:
            errors.append((e.error if e else None) or "semantic_unavailable")

    if ser_req:
        ser = probe_acoustic_ser(settings)
        ser_ready = bool(ser.loaded and not ser.failed and not ser.is_stub)
        if ser.fallbacks_used:
            fallback = True
        if ser.model_identifiers:
            model_ids["acoustic_ser"] = str(
                ser.model_identifiers.get("model_name")
                or ser.model_identifiers.get("engine")
                or "ser"
            )
        if not ser_ready:
            errors.append(ser.error or "acoustic_ser_unavailable")

    load_ms = (perf_counter() - started) * 1000.0
    ok = True
    if ling_req and (not asr_ready or not semantic_ready):
        ok = False
    if ser_req and not ser_ready:
        ok = False
    if fallback:
        ok = False

    return MlReadinessSnapshot(
        status="ready" if ok else "unavailable",
        asr_ready=asr_ready,
        semantic_ready=semantic_ready,
        acoustic_ser_ready=ser_ready,
        linguistic_required=ling_req,
        acoustic_ser_required=ser_req,
        fallback_detected=fallback,
        cold_start_load_ms=round(load_ms, 1),
        model_ids=model_ids,
        detail="; ".join(errors) if errors else "ok",
        probed_at_unix=time(),
    )


def warmup_ml_providers(settings: Settings) -> MlReadinessSnapshot:
    """Load required models once; store snapshot for /ready."""
    logger.info(
        "ml_warmup_start linguistic=%s acoustic_ser=%s",
        settings.linguistic_enabled,
        settings.acoustic_ser_enabled,
    )
    snap = assess_ml_readiness(settings)
    set_ml_readiness_snapshot(snap)
    logger.info(
        "ml_warmup_done status=%s asr=%s semantic=%s ser=%s fallback=%s load_ms=%s",
        snap.status,
        snap.asr_ready,
        snap.semantic_ready,
        snap.acoustic_ser_ready,
        snap.fallback_detected,
        snap.cold_start_load_ms,
    )
    return snap
