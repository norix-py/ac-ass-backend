"""Batch service: create, upload, validate, start, query, download."""

from __future__ import annotations

import csv
import io
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.batch.archive import extract_zip_safely, looks_like_zip, sanitize_upload_filename
from app.batch.errors import BatchValidationError
from app.batch.lifecycle import BatchFileProcessStatus, BatchLifecycleStatus
from app.batch.processor import utcnow
from app.batch.validation import validate_batch_directory
from app.config.settings import Settings
from app.domain.internals import FileStatus
from app.domain.schema import CONTRACT_FIELDS
from app.exceptions import AppError
from app.persistence.models import BatchFileRow, BatchRow
from app.privacy.retention import delete_upload_zip


class BatchService:
    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    def create_batch(self) -> BatchRow:
        batch_id = str(uuid.uuid4())
        root = (self.settings.artifacts_dir / "batches" / batch_id).resolve()
        input_dir = root / "input"
        input_dir.mkdir(parents=True, exist_ok=False)
        batch = BatchRow(
            id=batch_id,
            status=BatchLifecycleStatus.UPLOADED.value,
            root_path=str(root),
            input_path=str(input_dir),
            created_at=utcnow(),
        )
        self.session.add(batch)
        self.session.flush()
        return batch

    def upload_archive(self, batch_id: str, *, filename: str, data: bytes) -> BatchRow:
        batch = self._get_batch(batch_id)
        self._require_status(batch, {BatchLifecycleStatus.UPLOADED, BatchLifecycleStatus.FAILED})
        # Allow re-upload only before successful validation/processing
        if batch.status == BatchLifecycleStatus.FAILED.value and batch.started_at is not None:
            raise AppError(
                "Cannot re-upload a batch that already started processing.",
                status_code=409,
                code="invalid_batch_state",
            )

        if not filename.lower().endswith(".zip"):
            raise AppError(
                "Only ZIP archives are accepted for batch upload.",
                status_code=400,
                code="unsupported_upload",
            )
        try:
            safe_name = sanitize_upload_filename(filename)
        except BatchValidationError as exc:
            raise AppError(exc.message, status_code=400, code=exc.code) from exc

        if not looks_like_zip(data):
            raise AppError(
                "Uploaded file is not a valid ZIP archive.",
                status_code=400,
                code="not_a_zip",
            )

        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(data) > max_bytes:
            raise AppError(
                "Upload exceeds the configured size limit.",
                status_code=413,
                code="upload_too_large",
                details={"max_upload_mb": self.settings.max_upload_mb},
            )

        root = Path(batch.root_path)
        root.mkdir(parents=True, exist_ok=True)
        archive_path = root / "upload.zip"
        archive_path.write_bytes(data)

        input_dir = Path(batch.input_path)
        input_dir.mkdir(parents=True, exist_ok=True)
        self._clear_directory(input_dir)

        # Reset prior file rows / failure state for a fresh upload.
        for existing in list(batch.files):
            self.session.delete(existing)
        batch.fatal_code = None
        batch.fatal_message = None
        batch.validation_issues_json = "[]"
        batch.total_files = 0
        batch.processable_count = 0
        batch.processed_count = 0
        batch.failed_count = 0
        batch.completed_count = 0
        batch.completed_at = None
        batch.validated_at = None
        batch.started_at = None

        try:
            extract_zip_safely(
                archive_path,
                input_dir,
                max_uncompressed_bytes=max_bytes,
            )
        except BatchValidationError as exc:
            batch.status = BatchLifecycleStatus.FAILED.value
            batch.fatal_code = exc.code
            batch.fatal_message = exc.message
            batch.original_archive_name = safe_name
            batch.uploaded_at = utcnow()
            batch.completed_at = utcnow()
            self.session.flush()
            self.session.commit()
            raise AppError(exc.message, status_code=400, code=exc.code) from exc

        if self.settings.delete_upload_zip_after_extract:
            delete_upload_zip(root)

        batch.status = BatchLifecycleStatus.UPLOADED.value
        batch.original_archive_name = safe_name
        batch.uploaded_at = utcnow()
        self.session.flush()
        return batch

    def validate_batch(self, batch_id: str) -> BatchRow:
        batch = self._get_batch(batch_id)
        self._require_status(batch, {BatchLifecycleStatus.UPLOADED})

        batch.status = BatchLifecycleStatus.VALIDATING.value
        self.session.flush()

        input_dir = Path(batch.input_path)
        result = validate_batch_directory(input_dir, settings=self.settings)

        if not result.can_proceed:
            batch.status = BatchLifecycleStatus.FAILED.value
            batch.fatal_code = result.fatal_code
            batch.fatal_message = result.fatal_message
            batch.completed_at = utcnow()
            batch.validated_at = utcnow()
            batch.validation_issues_json = json.dumps(
                [issue.model_dump() for issue in result.issues]
            )
            self.session.flush()
            return batch

        # Replace file rows from validation outcome.
        for existing in list(batch.files):
            self.session.delete(existing)
        self.session.flush()

        processable = 0
        failed = 0
        for record in result.files:
            stored = None
            size = None
            path = input_dir / record.original_filename
            if path.is_file():
                stored = str(path.resolve())
                size = path.stat().st_size

            is_processable = record.status == FileStatus.PROCESSABLE
            if is_processable:
                file_status = BatchFileProcessStatus.PENDING.value
                processable += 1
                err_code = None
                err_msg = None
            else:
                file_status = BatchFileProcessStatus.FAILED.value
                failed += 1
                issue = record.issues[0] if record.issues else None
                err_code = issue.code if issue else record.status.value
                err_msg = issue.message if issue else f"Validation status: {record.status.value}"

            expected_json = None
            if record.expected is not None:
                expected_json = json.dumps(record.expected.to_contract_dict())

            self.session.add(
                BatchFileRow(
                    batch_id=batch.id,
                    original_filename=record.original_filename,
                    status=file_status,
                    stored_path=stored,
                    size_bytes=size,
                    validation_status=record.status.value,
                    error_code=err_code,
                    error_message=err_msg,
                    expected_json=expected_json,
                    processable=is_processable,
                    created_at=utcnow(),
                    completed_at=utcnow() if not is_processable else None,
                )
            )

        batch.manifest_name = result.manifest_name
        batch.total_files = len(result.files)
        batch.processable_count = processable
        batch.failed_count = failed
        batch.processed_count = 0
        batch.completed_count = 0
        batch.validation_issues_json = json.dumps(
            [issue.model_dump() for issue in result.issues]
        )
        batch.validated_at = utcnow()
        batch.status = BatchLifecycleStatus.READY.value
        self.session.flush()
        self.session.expire(batch, ["files"])
        return self._get_batch(batch_id)

    def start_processing(self, batch_id: str) -> BatchRow:
        batch = self._get_batch(batch_id)
        self._require_status(batch, {BatchLifecycleStatus.READY})

        batch.status = BatchLifecycleStatus.PROCESSING.value
        batch.started_at = utcnow()
        batch.processed_count = 0
        batch.completed_count = 0
        # Keep validation-time failed_count; processing failures add to it.
        self.session.flush()
        # Caller schedules work AFTER the request transaction commits
        # (see routes + BackgroundTasks) so SQLite is not locked mid-request.
        return batch

    # --- queries ---

    def list_batches(self, *, limit: int = 50) -> list[BatchRow]:
        stmt = (
            select(BatchRow)
            .options(selectinload(BatchRow.files))
            .order_by(BatchRow.created_at.desc())
            .limit(max(1, min(limit, 200)))
        )
        return list(self.session.scalars(stmt).all())

    def get_batch(self, batch_id: str) -> BatchRow:
        return self._get_batch(batch_id)

    def list_results(self, batch_id: str) -> list[BatchFileRow]:
        batch = self._get_batch(batch_id)
        return list(batch.files)

    def get_file_result(self, batch_id: str, filename: str) -> BatchFileRow:
        batch = self._get_batch(batch_id)
        for row in batch.files:
            if row.original_filename == filename:
                return row
        raise AppError(
            f"File not found in batch: {filename}",
            status_code=404,
            code="file_not_found",
        )

    def resolve_audio_path(self, batch_id: str, filename: str) -> Path:
        """Return on-disk path for authenticated playback — never expose raw paths in API JSON."""
        row = self.get_file_result(batch_id, filename)
        if not row.stored_path:
            raise AppError("Audio is not available for this file.", status_code=404, code="audio_unavailable")
        path = Path(row.stored_path).resolve()
        input_root = Path(self._get_batch(batch_id).input_path).resolve()
        try:
            if not path.is_relative_to(input_root) or not path.is_file():
                raise AppError(
                    "Audio is not available for this file.",
                    status_code=404,
                    code="audio_unavailable",
                )
        except ValueError as exc:
            raise AppError(
                "Audio is not available for this file.",
                status_code=404,
                code="audio_unavailable",
            ) from exc
        return path

    def batch_summary(self, batch: BatchRow) -> dict[str, Any]:
        return {
            "id": batch.id,
            "status": batch.status,
            "original_archive_name": batch.original_archive_name,
            "total_files": batch.total_files,
            "processed_count": batch.processed_count,
            "failed_count": batch.failed_count,
            "completed_count": batch.completed_count,
            "progress": round(
                (
                    sum(
                        1
                        for f in batch.files
                        if f.status
                        in (
                            BatchFileProcessStatus.COMPLETED.value,
                            BatchFileProcessStatus.FAILED.value,
                        )
                    )
                    / batch.total_files
                )
                if batch.total_files
                else 0.0,
                4,
            ),
            "created_at": _iso(batch.created_at),
            "started_at": _iso(batch.started_at),
            "completed_at": _iso(batch.completed_at),
        }

    def download_json(self, batch_id: str) -> dict[str, Any]:
        batch = self._get_batch(batch_id)
        return {
            "batch_id": batch.id,
            "status": batch.status,
            "original_archive_name": batch.original_archive_name,
            "created_at": _iso(batch.created_at),
            "started_at": _iso(batch.started_at),
            "completed_at": _iso(batch.completed_at),
            "total_files": batch.total_files,
            "processed_count": batch.processed_count,
            "failed_count": batch.failed_count,
            "completed_count": batch.completed_count,
            "results": [_file_payload(f) for f in batch.files],
        }

    def download_csv(self, batch_id: str) -> str:
        batch = self._get_batch(batch_id)
        buffer = io.StringIO()
        fieldnames = [
            "name",
            "status",
            "error_code",
            "error_message",
            *CONTRACT_FIELDS,
        ]
        writer = csv.DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader()
        for row in batch.files:
            record: dict[str, Any] = {
                "name": row.original_filename,
                "status": row.status,
                "error_code": row.error_code or "",
                "error_message": row.error_message or "",
            }
            for field in CONTRACT_FIELDS:
                record[field] = ""
            if row.result_json:
                try:
                    result = json.loads(row.result_json)
                    for field in CONTRACT_FIELDS:
                        value = result.get(field, "")
                        record[field] = value if value is not None else ""
                except json.JSONDecodeError:
                    pass
            writer.writerow(record)
        return buffer.getvalue()

    def batch_status_payload(self, batch: BatchRow) -> dict[str, Any]:
        finished = sum(
            1
            for f in batch.files
            if f.status
            in (BatchFileProcessStatus.COMPLETED.value, BatchFileProcessStatus.FAILED.value)
        )
        progress = finished / batch.total_files if batch.total_files else 0.0
        return {
            "id": batch.id,
            "status": batch.status,
            "original_archive_name": batch.original_archive_name,
            "manifest_name": batch.manifest_name,
            "total_files": batch.total_files,
            "processable_count": batch.processable_count,
            "processed_count": batch.processed_count,
            "failed_count": batch.failed_count,
            "completed_count": batch.completed_count,
            "progress": round(progress, 4),
            "created_at": _iso(batch.created_at),
            "uploaded_at": _iso(batch.uploaded_at),
            "validated_at": _iso(batch.validated_at),
            "started_at": _iso(batch.started_at),
            "completed_at": _iso(batch.completed_at),
            "fatal_code": batch.fatal_code,
            "fatal_message": batch.fatal_message,
            "validation_issues": json.loads(batch.validation_issues_json or "[]"),
            "files": [
                {
                    "original_filename": f.original_filename,
                    "status": f.status,
                    "validation_status": f.validation_status,
                    "processable": f.processable,
                    "error_code": f.error_code,
                    "error_message": f.error_message,
                }
                for f in batch.files
            ],
        }

    # --- internals ---

    def _get_batch(self, batch_id: str) -> BatchRow:
        stmt = (
            select(BatchRow)
            .where(BatchRow.id == batch_id)
            .options(selectinload(BatchRow.files))
        )
        batch = self.session.scalar(stmt)
        if batch is None:
            raise AppError("Batch not found.", status_code=404, code="batch_not_found")
        return batch

    def _require_status(self, batch: BatchRow, allowed: set[BatchLifecycleStatus]) -> None:
        current = BatchLifecycleStatus(batch.status)
        if current not in allowed:
            raise AppError(
                f"Batch status must be one of {[s.value for s in allowed]}; got {batch.status}.",
                status_code=409,
                code="invalid_batch_state",
                details={"status": batch.status},
            )

    @staticmethod
    def _clear_directory(directory: Path) -> None:
        if not directory.exists():
            return
        for child in directory.iterdir():
            if child.is_symlink() or child.is_file():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def _file_payload(row: BatchFileRow) -> dict[str, Any]:
    result = None
    if row.result_json:
        try:
            result = json.loads(row.result_json)
        except json.JSONDecodeError:
            result = None
    return {
        "original_filename": row.original_filename,
        "status": row.status,
        "validation_status": row.validation_status,
        "processable": row.processable,
        "error_code": row.error_code,
        "error_message": row.error_message,
        "runtime_ms": row.runtime_ms,
        "result": result,
    }
