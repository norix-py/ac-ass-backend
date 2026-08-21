"""FastAPI dependencies."""

from __future__ import annotations

from collections.abc import Generator

from fastapi import Depends
from sqlalchemy.orm import Session

from app.batch.service import BatchService
from app.config.settings import Settings, get_settings
from app.persistence.session import get_db_session


def get_settings_dep() -> Settings:
    return get_settings()


def get_batch_service(
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings_dep),
) -> BatchService:
    return BatchService(session, settings)
