"""Batch processing HTTP API."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response

from app.api.auth_session import get_current_username
from app.api.deps import get_batch_service, get_settings_dep
from app.batch.processor import schedule_batch_processing
from app.batch.service import BatchService, _file_payload
from app.config.settings import Settings
from app.exceptions import AppError

router = APIRouter(
    prefix="/api/batches",
    tags=["batches"],
    dependencies=[Depends(get_current_username)],
)


@router.post("")
def create_batch(service: BatchService = Depends(get_batch_service)) -> dict:
    """Create an empty batch in `uploaded` state."""
    batch = service.create_batch()
    return {"id": batch.id, "status": batch.status, "created_at": batch.created_at.isoformat()}


@router.get("")
def list_batches(service: BatchService = Depends(get_batch_service)) -> dict:
    batches = service.list_batches()
    return {"batches": [service.batch_summary(b) for b in batches]}


@router.post("/{batch_id}/upload")
async def upload_batch_archive(
    batch_id: str,
    file: UploadFile = File(...),
    service: BatchService = Depends(get_batch_service),
    settings: Settings = Depends(get_settings_dep),
) -> dict:
    """Upload a ZIP archive. Extracts securely into the batch input directory."""
    filename = file.filename or "upload.zip"
    data = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise AppError(
            f"Upload exceeds max_upload_mb={settings.max_upload_mb}.",
            status_code=413,
            code="upload_too_large",
        )
    batch = service.upload_archive(batch_id, filename=filename, data=data)
    return service.batch_status_payload(batch)


@router.post("/{batch_id}/validate")
def validate_batch(
    batch_id: str,
    service: BatchService = Depends(get_batch_service),
) -> dict:
    """Validate manifest + audio. Per-file issues do not fail an otherwise-valid batch."""
    batch = service.validate_batch(batch_id)
    return service.batch_status_payload(batch)


@router.post("/{batch_id}/start")
def start_batch(
    batch_id: str,
    service: BatchService = Depends(get_batch_service),
    settings: Settings = Depends(get_settings_dep),
) -> dict:
    """
    Start processing asynchronously.

    Returns immediately with status `processing`. Poll GET /api/batches/{id}.
    The DB transaction is committed before work is scheduled so SQLite is not locked.
    """
    batch = service.start_processing(batch_id)
    payload = service.batch_status_payload(batch)
    service.session.commit()
    schedule_batch_processing(batch_id, settings=settings)
    return payload


@router.get("/{batch_id}")
def get_batch_status(
    batch_id: str,
    service: BatchService = Depends(get_batch_service),
) -> dict:
    batch = service.get_batch(batch_id)
    return service.batch_status_payload(batch)


@router.get("/{batch_id}/results")
def list_batch_results(
    batch_id: str,
    service: BatchService = Depends(get_batch_service),
) -> dict:
    rows = service.list_results(batch_id)
    return {
        "batch_id": batch_id,
        "results": [_file_payload(row) for row in rows],
    }


@router.get("/{batch_id}/results/{filename}")
def get_individual_result(
    batch_id: str,
    filename: str,
    service: BatchService = Depends(get_batch_service),
) -> dict:
    row = service.get_file_result(batch_id, filename)
    return _file_payload(row)


@router.get("/{batch_id}/audio/{filename}")
def stream_batch_audio(
    batch_id: str,
    filename: str,
    service: BatchService = Depends(get_batch_service),
) -> FileResponse:
    """Authenticated audio playback — does not expose filesystem paths in JSON."""
    path = service.resolve_audio_path(batch_id, filename)
    media = _guess_media_type(path)
    return FileResponse(
        path,
        media_type=media,
        filename=Path(filename).name,
        content_disposition_type="inline",
    )


@router.get("/{batch_id}/download")
def download_results(
    batch_id: str,
    format: str = "json",
    service: BatchService = Depends(get_batch_service),
) -> Response:
    fmt = format.lower().strip()
    if fmt == "json":
        payload = service.download_json(batch_id)
        return JSONResponse(payload)
    if fmt == "csv":
        csv_text = service.download_csv(batch_id)
        return PlainTextResponse(
            csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="batch_{batch_id}_results.csv"'
            },
        )
    raise AppError(
        "format must be csv or json",
        status_code=400,
        code="invalid_download_format",
    )


def _guess_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
    }.get(ext, "application/octet-stream")
