"""Database engine / session lifecycle for the API process."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.persistence.database import Base, make_engine, make_session_factory

_engine: Engine | None = None
_session_factory: sessionmaker | None = None


def get_engine(database_url: str | None = None) -> Engine:
    global _engine, _session_factory
    if _engine is None:
        if not database_url:
            from app.config.settings import get_settings

            settings = get_settings()
            database_url = settings.database_url
            busy = settings.database_busy_timeout_ms
        else:
            busy = 30000
            try:
                from app.config.settings import get_settings

                busy = get_settings().database_busy_timeout_ms
            except Exception:  # noqa: BLE001
                busy = 30000
        from app.persistence.database import make_engine as _make

        _engine = _make(database_url, busy_timeout_ms=busy)
        _session_factory = make_session_factory(_engine)
    return _engine


def get_session_factory(database_url: str | None = None) -> sessionmaker:
    get_engine(database_url)
    assert _session_factory is not None
    return _session_factory


def init_db(database_url: str | None = None) -> None:
    """Create tables if missing. Safe to call multiple times."""
    # Import models so metadata is registered.
    from app.persistence import models as _models  # noqa: F401

    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)


def reset_db_state() -> None:
    """Test helper: dispose engine so the next call rebinds to a new URL."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None


@contextmanager
def session_scope(database_url: str | None = None) -> Generator[Session, None, None]:
    factory = get_session_factory(database_url)
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db_session() -> Generator[Session, None, None]:
    """FastAPI dependency."""
    factory = get_session_factory()
    session: Session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
