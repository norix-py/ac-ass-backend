"""Batch processing orchestration — simple, reliable, concurrency-ready."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from sqlalchemy.orm import Session

from app.audio.errors import AudioDecodeError
from app.batch.lifecycle import BatchFileProcessStatus, BatchLifecycleStatus
from app.config.settings import Settings, get_settings
from app.inference.orchestrator import run_inference_on_path
from app.persistence.models import BatchFileRow, BatchRow
from app.persistence.session import session_scope

logger = logging.getLogger("autoace.batch.processor")

_executor: ThreadPoolExecutor | None = None
_executor_lock = Lock()
_active_batches: set[str] = set()
_active_lock = Lock()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _get_executor(settings: Settings) -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            workers = max(1, int(settings.batch_worker_concurrency))
            _executor = ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="autoace-batch",
            )
        return _executor


def reset_processor_state() -> None:
    """Test helper."""
    global _executor
    with _executor_lock:
        if _executor is not None:
            _executor.shutdown(wait=False, cancel_futures=True)
            _executor = None
    with _active_lock:
        _active_batches.clear()


def schedule_batch_processing(batch_id: str, *, settings: Settings | None = None) -> None:
    """
    Kick off background processing. Returns immediately.

    First implementation uses a bounded thread pool (default concurrency=1)
    so the HTTP start request is never blocked for the full batch.
    """
    settings = settings or get_settings()
    with _active_lock:
        if batch_id in _active_batches:
            return
        _active_batches.add(batch_id)

    executor = _get_executor(settings)
    executor.submit(_run_batch_job, batch_id, settings.database_url, settings.worker_safe_dump())


def _settings_from_dump(dump: dict) -> Settings:
    return Settings.model_validate(dump)


def _run_batch_job(batch_id: str, database_url: str, settings_dump: dict) -> None:
    try:
        settings = _settings_from_dump(settings_dump)
        process_batch_files(batch_id, database_url=database_url, settings=settings)
    except Exception:  # noqa: BLE001
        logger.exception("batch_job_failed batch_id=%s", batch_id)
        try:
            with session_scope(database_url) as session:
                batch = session.get(BatchRow, batch_id)
                if batch and batch.status == BatchLifecycleStatus.PROCESSING.value:
                    batch.status = BatchLifecycleStatus.FAILED.value
                    batch.fatal_code = "processing_crashed"
                    batch.fatal_message = "Batch processing crashed unexpectedly."
                    batch.completed_at = utcnow()
        except Exception:  # noqa: BLE001
            logger.exception("failed_to_mark_batch_failed batch_id=%s", batch_id)
    finally:
        with _active_lock:
            _active_batches.discard(batch_id)


def process_batch_files(
    batch_id: str,
    *,
    database_url: str | None = None,
    settings: Settings | None = None,
) -> None:
    """
    Process pending files one-at-a-time in this worker.

    Malformed / undecodable audio fails that file only — never aborts siblings.
    Designed so a future change can fan out files across the pool.
    """
    settings = settings or get_settings()
    with session_scope(database_url) as session:
        batch = session.get(BatchRow, batch_id)
        if batch is None:
            return
        pending = [
            f.id
            for f in batch.files
            if f.processable and f.status == BatchFileProcessStatus.PENDING.value
        ]

    for file_id in pending:
        _process_one_file(batch_id, file_id, database_url=database_url, settings=settings)

    _finalize_batch(batch_id, database_url=database_url, settings=settings)


def _process_one_file(
    batch_id: str,
    file_id: int,
    *,
    database_url: str | None,
    settings: Settings,
) -> None:
    with session_scope(database_url) as session:
        row = session.get(BatchFileRow, file_id)
        if row is None or row.batch_id != batch_id:
            return
        if row.status != BatchFileProcessStatus.PENDING.value:
            return
        row.status = BatchFileProcessStatus.PROCESSING.value
        row.started_at = utcnow()
        stored = row.stored_path
        filename = row.original_filename

    try:
        if not stored:
            raise AudioDecodeError("No stored audio path for file.")
        path = Path(stored)
        if not path.is_file():
            raise AudioDecodeError(f"Audio file missing on disk: {filename}")
        payload = run_inference_on_path(path, settings=settings, include_evidence=False)
        result = payload["result"]
        runtime_ms = float(payload.get("meta", {}).get("runtime_ms") or 0.0)
        with session_scope(database_url) as session:
            row = session.get(BatchFileRow, file_id)
            batch = session.get(BatchRow, batch_id)
            if row is None or batch is None:
                return
            import json

            row.status = BatchFileProcessStatus.COMPLETED.value
            row.result_json = json.dumps(result)
            row.runtime_ms = runtime_ms
            row.completed_at = utcnow()
            row.error_code = None
            row.error_message = None
            batch.processed_count = int(batch.processed_count) + 1
            batch.completed_count = int(batch.completed_count) + 1
    except Exception as exc:  # noqa: BLE001 - isolate per-file failures
        reason = _concise_failure(exc)
        code = getattr(exc, "code", None) or type(exc).__name__
        if isinstance(exc, AudioDecodeError):
            code = "malformed_audio"
        logger.warning(
            "batch_file_failed batch_id=%s file=%s code=%s%s",
            batch_id,
            filename if settings.log_sensitive_debug else _filename_token(filename),
            code,
            f" reason={reason}" if settings.log_sensitive_debug else "",
        )
        with session_scope(database_url) as session:
            row = session.get(BatchFileRow, file_id)
            batch = session.get(BatchRow, batch_id)
            if row is None or batch is None:
                return
            row.status = BatchFileProcessStatus.FAILED.value
            row.error_code = str(code)[:64]
            row.error_message = reason
            row.completed_at = utcnow()
            batch.processed_count = int(batch.processed_count) + 1
            batch.failed_count = int(batch.failed_count) + 1


def _finalize_batch(
    batch_id: str,
    *,
    database_url: str | None,
    settings: Settings | None = None,
) -> None:
    settings = settings or get_settings()
    with session_scope(database_url) as session:
        batch = session.get(BatchRow, batch_id)
        if batch is None:
            return
        files = list(batch.files)
        processable = [f for f in files if f.processable]
        if not processable:
            # Nothing to run — ready batch with only validation failures
            if any(f.status == BatchFileProcessStatus.FAILED.value for f in files):
                batch.status = BatchLifecycleStatus.COMPLETED_WITH_ERRORS.value
            else:
                batch.status = BatchLifecycleStatus.COMPLETED.value
            batch.completed_at = utcnow()
            _apply_post_batch_cleanup(batch, settings=settings)
            return

        still_pending = any(
            f.status
            in (
                BatchFileProcessStatus.PENDING.value,
                BatchFileProcessStatus.PROCESSING.value,
            )
            for f in processable
        )
        if still_pending:
            return

        any_failed = any(
            f.status == BatchFileProcessStatus.FAILED.value for f in files
        )
        all_failed = processable and all(
            f.status == BatchFileProcessStatus.FAILED.value for f in processable
        )
        if all_failed and not any(
            f.status == BatchFileProcessStatus.COMPLETED.value for f in files
        ):
            # All processable failed — still completed_with_errors (partial), not batch crash
            batch.status = BatchLifecycleStatus.COMPLETED_WITH_ERRORS.value
        elif any_failed:
            batch.status = BatchLifecycleStatus.COMPLETED_WITH_ERRORS.value
        else:
            batch.status = BatchLifecycleStatus.COMPLETED.value
        batch.completed_at = utcnow()
        _apply_post_batch_cleanup(batch, settings=settings)


def _apply_post_batch_cleanup(batch: BatchRow, *, settings: Settings) -> None:
    from app.privacy.retention import cleanup_batch_audio_files

    cleanup_batch_audio_files(batch, settings=settings)


def _filename_token(filename: str) -> str:
    import hashlib

    digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:10]
    return f"sha256:{digest}"


def _concise_failure(exc: BaseException) -> str:
    message = str(exc).strip() or type(exc).__name__
    # Keep failure reasons concise for persistence / UI.
    if len(message) > 280:
        return message[:277] + "..."
    return message


# Back-compat name used by older stubs / docs.
def process_batch(batch_id: str, *, settings: Settings | None = None) -> None:
    process_batch_files(batch_id, settings=settings)
