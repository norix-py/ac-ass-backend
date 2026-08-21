from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config.settings import Settings, get_settings
from app.ml_readiness import get_ml_readiness_snapshot
from app.persistence.database import check_database_ready

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str
    version: str


class ReadyCheck(BaseModel):
    name: str
    ok: bool
    detail: str = ""


class ReadyResponse(BaseModel):
    status: str
    # Application vs ML: alive is /health; this payload is full readiness.
    asr_ready: bool | None = None
    semantic_ready: bool | None = None
    acoustic_ser_ready: bool | None = None
    ml_status: str | None = None
    fallback_detected: bool | None = None
    checks: list[ReadyCheck] = Field(default_factory=list)


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Liveness: the process is up and configuration has loaded (ML may still be warming)."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.pipeline_version,
    )


@router.get("/ready", response_model=ReadyResponse)
def ready(settings: Settings = Depends(get_settings)) -> JSONResponse:
    """
    Readiness: runtime dirs, persistence, and (when System D ML heads are on)
    required providers actually loaded — not stubs / silent fallbacks.
    """
    checks: list[ReadyCheck] = []

    artifacts_ok = settings.artifacts_dir.exists() and settings.artifacts_dir.is_dir()
    checks.append(
        ReadyCheck(
            name="artifacts_dir",
            ok=artifacts_ok,
            detail="configured" if artifacts_ok else "missing",
        )
    )

    db_ok, _db_detail = check_database_ready(settings.database_url)
    checks.append(ReadyCheck(name="database", ok=db_ok, detail="ok" if db_ok else "unavailable"))

    asr_ready: bool | None = None
    semantic_ready: bool | None = None
    ser_ready: bool | None = None
    ml_status: str | None = None
    fallback_detected: bool | None = None
    ml_ok = True

    needs_ml = bool(settings.linguistic_enabled or settings.acoustic_ser_enabled)
    if needs_ml:
        snap = get_ml_readiness_snapshot()
        if snap is None:
            ml_ok = False
            ml_status = "warming"
            checks.append(
                ReadyCheck(
                    name="ml_providers",
                    ok=False,
                    detail="warmup_pending",
                )
            )
        else:
            asr_ready = snap.asr_ready
            semantic_ready = snap.semantic_ready
            ser_ready = snap.acoustic_ser_ready
            ml_status = snap.status
            fallback_detected = snap.fallback_detected
            ml_ok = snap.ready and not snap.fallback_detected
            checks.append(
                ReadyCheck(
                    name="ml_providers",
                    ok=ml_ok,
                    detail=snap.detail if not ml_ok else "ok",
                )
            )
            if settings.linguistic_enabled:
                checks.append(
                    ReadyCheck(
                        name="asr",
                        ok=bool(asr_ready),
                        detail="ready" if asr_ready else "unavailable",
                    )
                )
                checks.append(
                    ReadyCheck(
                        name="semantic",
                        ok=bool(semantic_ready),
                        detail="ready" if semantic_ready else "unavailable",
                    )
                )
            if settings.acoustic_ser_enabled:
                checks.append(
                    ReadyCheck(
                        name="acoustic_ser",
                        ok=bool(ser_ready),
                        detail="ready" if ser_ready else "unavailable",
                    )
                )
    else:
        ml_status = "not_required"
        checks.append(ReadyCheck(name="ml_providers", ok=True, detail="not_required"))

    all_ok = all(check.ok for check in checks) and ml_ok
    payload = ReadyResponse(
        status="ok" if all_ok else "unavailable",
        asr_ready=asr_ready,
        semantic_ready=semantic_ready,
        acoustic_ser_ready=ser_ready,
        ml_status=ml_status,
        fallback_detected=fallback_detected,
        checks=checks,
    )
    return JSONResponse(
        status_code=200 if all_ok else 503,
        content=payload.model_dump(),
    )
