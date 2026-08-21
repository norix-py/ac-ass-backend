"""Privacy-aware retention helpers for confidential call audio."""

from __future__ import annotations

import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config.settings import Settings
from app.persistence.models import BatchRow

logger = logging.getLogger("autoace.privacy.retention")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def delete_upload_zip(batch_root: Path) -> bool:
    archive = batch_root / "upload.zip"
    if archive.is_file():
        archive.unlink()
        return True
    return False


def clear_extracted_audio(input_dir: Path) -> int:
    """Remove extracted audio from a batch input directory. Returns files removed."""
    if not input_dir.exists():
        return 0
    removed = 0
    for child in list(input_dir.iterdir()):
        try:
            if child.is_symlink() or child.is_file():
                child.unlink()
                removed += 1
            elif child.is_dir():
                shutil.rmtree(child)
                removed += 1
        except OSError:
            logger.warning("retention_unlink_failed")
    return removed


def cleanup_batch_audio_files(batch: BatchRow, *, settings: Settings) -> None:
    """
    Apply post-processing audio cleanup for one batch.

    Predictions remain in the database. Playback becomes unavailable after
    extracted files are removed.
    """
    root = Path(batch.root_path)
    if settings.delete_upload_zip_after_extract:
        delete_upload_zip(root)
    if settings.cleanup_audio_after_batch:
        clear_extracted_audio(Path(batch.input_path))
        # Clear stored paths so API returns audio_unavailable instead of FS errors.
        for row in batch.files:
            row.stored_path = None


def purge_expired_batch_audio(session: Session, *, settings: Settings) -> int:
    """
    Delete on-disk audio for batches older than audio_retention_hours.

    Returns the number of batch directories purged. Database prediction rows are kept.
    """
    hours = float(settings.audio_retention_hours)
    if hours <= 0:
        return 0

    cutoff = utcnow() - timedelta(hours=hours)
    batches = list(session.scalars(select(BatchRow)))
    purged = 0
    for batch in batches:
        stamp = batch.completed_at or batch.uploaded_at or batch.created_at
        if stamp is None:
            continue
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        if stamp > cutoff:
            continue
        root = Path(batch.root_path)
        input_dir = Path(batch.input_path)
        had_files = False
        if input_dir.exists() and any(input_dir.iterdir()):
            clear_extracted_audio(input_dir)
            had_files = True
        if delete_upload_zip(root):
            had_files = True
        if had_files:
            for row in batch.files:
                row.stored_path = None
            purged += 1
            logger.info(
                "purged_expired_batch_audio batch_id=%s retention_hours=%s",
                batch.id,
                hours,
            )
    return purged
