from collections.abc import Callable
from contextlib import asynccontextmanager
from time import perf_counter
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response

from app import __version__
from app.api.exception_handlers import register_exception_handlers
from app.api.routes import api_router
from app.config.settings import get_settings
from app.logging import configure_logging
from app.persistence.session import init_db, session_scope
from app.privacy.retention import purge_expired_batch_audio


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.log_json)
    settings.ensure_runtime_dirs()
    init_db(settings.database_url)
    if settings.purge_expired_batches_on_startup:
        try:
            with session_scope(settings.database_url) as session:
                purge_expired_batch_audio(session, settings=settings)
        except Exception:  # noqa: BLE001 - startup cleanup must not block serving
            logging.getLogger("autoace.privacy.retention").exception("startup_purge_failed")

    # System D: probe/load ASR + semantic + SER before serving as ready.
    # /health stays up once uvicorn accepts connections; /ready waits on this snapshot.
    if settings.linguistic_enabled or settings.acoustic_ser_enabled:
        try:
            from app.ml_readiness import warmup_ml_providers

            snap = warmup_ml_providers(settings)
            if not snap.ready or snap.fallback_detected:
                logging.getLogger("autoace.ml_readiness").error(
                    "ml_warmup_failed status=%s detail=%s",
                    snap.status,
                    snap.detail,
                )
                if settings.app_env == "production" and settings.strict_models:
                    raise RuntimeError(
                        f"System D ML warmup failed: {snap.detail or snap.status}"
                    )
        except Exception:
            logging.getLogger("autoace.ml_readiness").exception("ml_warmup_exception")
            if settings.app_env == "production" and settings.strict_models:
                raise
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=__version__,
        docs_url="/docs" if settings.app_env != "production" else None,
        redoc_url=None,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Accept", "Content-Type", "Authorization"],
    )
    register_exception_handlers(application)
    application.include_router(api_router)

    @application.middleware("http")
    async def log_requests(request: Request, call_next: Callable) -> Response:
        started = perf_counter()
        response = await call_next(request)
        duration_ms = round((perf_counter() - started) * 1000.0, 2)
        response.headers["X-Process-Time-ms"] = str(duration_ms)
        return response

    return application


app = create_app()
