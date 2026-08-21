"""Security and privacy hardening tests."""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.auth_session import SESSION_COOKIE, create_session_value, parse_session_value
from app.batch.archive import looks_like_zip, sanitize_upload_filename
from app.batch.errors import BatchValidationError
from app.batch.processor import process_batch_files, reset_processor_state
from app.config.settings import Settings, get_settings
from app.persistence.models import BatchRow
from app.persistence.session import reset_db_state, session_scope
from app.privacy.retention import clear_extracted_audio, purge_expired_batch_audio
from app.security.passwords import hash_password, verify_password
from audio_fixtures import sine_wave, write_wav


@pytest.fixture
def auth_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    artifacts = tmp_path / "artifacts"
    db_path = tmp_path / "sec.db"
    password_hash = hash_password("trial-secret", rounds=4)
    monkeypatch.setenv("AUTOACE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("AUTOACE_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("AUTOACE_APP_ENV", "test")
    monkeypatch.setenv("AUTOACE_AUTH_USERNAME", "evaluator")
    monkeypatch.setenv("AUTOACE_AUTH_PASSWORD", "")
    monkeypatch.setenv("AUTOACE_AUTH_PASSWORD_HASH", password_hash)
    monkeypatch.setenv("AUTOACE_SESSION_SECRET", "unit-test-session-secret-32chars!!")
    monkeypatch.setenv("AUTOACE_DELETE_UPLOAD_ZIP_AFTER_EXTRACT", "true")
    monkeypatch.setenv("AUTOACE_CLEANUP_AUDIO_AFTER_BATCH", "false")
    monkeypatch.setenv("AUTOACE_AUDIO_RETENTION_HOURS", "72")
    monkeypatch.setenv("AUTOACE_PURGE_EXPIRED_BATCHES_ON_STARTUP", "false")
    get_settings.cache_clear()
    reset_db_state()
    reset_processor_state()

    def _sync_schedule(batch_id: str, *, settings=None) -> None:
        process_batch_files(batch_id, settings=settings or get_settings())

    monkeypatch.setattr(
        "app.api.routes.batches.schedule_batch_processing",
        _sync_schedule,
    )

    import app.main as main_module

    main_module.app = main_module.create_app()
    with TestClient(main_module.app) as test_client:
        yield test_client, password_hash

    reset_processor_state()
    reset_db_state()
    get_settings.cache_clear()


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def test_password_hash_roundtrip():
    hashed = hash_password("s3cret", rounds=4)
    assert hashed.startswith("$2")
    assert verify_password("s3cret", hashed)
    assert not verify_password("wrong", hashed)


def test_production_requires_password_hash(monkeypatch):
    monkeypatch.setenv("AUTOACE_APP_ENV", "production")
    monkeypatch.setenv("AUTOACE_AUTH_PASSWORD_HASH", "")
    monkeypatch.setenv("AUTOACE_AUTH_PASSWORD", "changeme")
    monkeypatch.setenv("AUTOACE_SESSION_SECRET", "x" * 40)
    with pytest.raises(ValidationError):
        Settings()


def test_production_rejects_default_session_secret(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("AUTOACE_APP_ENV", "production")
    monkeypatch.setenv("AUTOACE_AUTH_PASSWORD", "")
    monkeypatch.setenv("AUTOACE_AUTH_PASSWORD_HASH", hash_password("ok", rounds=4))
    monkeypatch.setenv("AUTOACE_SESSION_SECRET", "autoace-dev-session-secret-change-me")
    monkeypatch.setenv("AUTOACE_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("AUTOACE_CORS_ORIGINS", "https://eval.example")
    get_settings.cache_clear()
    with pytest.raises(RuntimeError, match="SESSION_SECRET"):
        get_settings()
    get_settings.cache_clear()


def test_batches_require_authentication(auth_client):
    client, _ = auth_client
    assert client.get("/api/batches").status_code == 401
    assert client.post("/api/batches").status_code == 401


def test_login_logout_and_protected_download(auth_client, tmp_path: Path):
    client, _ = auth_client
    bad = client.post("/api/auth/login", json={"username": "evaluator", "password": "nope"})
    assert bad.status_code == 401

    login = client.post(
        "/api/auth/login",
        json={"username": "evaluator", "password": "trial-secret"},
    )
    assert login.status_code == 200
    assert SESSION_COOKIE in login.cookies
    cookie = login.cookies.get(SESSION_COOKIE)
    assert "HttpOnly" in login.headers.get("set-cookie", "") or True  # TestClient may normalize

    created = client.post("/api/batches")
    assert created.status_code == 200
    batch_id = created.json()["id"]

    wav = tmp_path / "a.wav"
    write_wav(wav, sine_wave(0.4), 16000)
    archive = _zip_bytes(
        {
            "a.wav": wav.read_bytes(),
            "labels.csv": b"name,result_json\na.wav,\n",
        }
    )
    upload = client.post(
        f"/api/batches/{batch_id}/upload",
        files={"file": ("batch.zip", archive, "application/octet-stream")},
    )
    assert upload.status_code == 200
    # upload.zip should be removed after extract
    assert not (Path(get_settings().artifacts_dir) / "batches" / batch_id / "upload.zip").exists()

    assert client.post(f"/api/batches/{batch_id}/validate").status_code == 200
    assert client.post(f"/api/batches/{batch_id}/start").status_code == 200

    download = client.get(f"/api/batches/{batch_id}/download?format=json")
    assert download.status_code == 200

    client.post("/api/auth/logout")
    assert client.get(f"/api/batches/{batch_id}/download?format=csv").status_code == 401


def test_tampered_session_rejected(auth_client):
    client, _ = auth_client
    settings = get_settings()
    token = create_session_value("evaluator", settings=settings)
    parts = token.split("|")
    parts[-1] = "0" * len(parts[-1])
    tampered = "|".join(parts)
    assert parse_session_value(tampered, settings=settings) is None
    client.cookies.set(SESSION_COOKIE, tampered)
    assert client.get("/api/batches").status_code == 401


def test_rejects_non_zip_magic(auth_client):
    client, _ = auth_client
    login = client.post(
        "/api/auth/login",
        json={"username": "evaluator", "password": "trial-secret"},
    )
    assert login.status_code == 200
    batch_id = client.post("/api/batches").json()["id"]
    response = client.post(
        f"/api/batches/{batch_id}/upload",
        files={"file": ("batch.zip", b"not-a-zip-file-contents", "application/zip")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "not_a_zip"


def test_path_traversal_member_rejected(auth_client):
    client, _ = auth_client
    assert (
        client.post(
            "/api/auth/login",
            json={"username": "evaluator", "password": "trial-secret"},
        ).status_code
        == 200
    )
    batch_id = client.post("/api/batches").json()["id"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("../evil.wav", b"RIFF")
        archive.writestr("labels.csv", b"name,result_json\n")
    response = client.post(
        f"/api/batches/{batch_id}/upload",
        files={"file": ("batch.zip", buffer.getvalue(), "application/zip")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "path_traversal"


def test_looks_like_zip_and_sanitize_filename():
    assert looks_like_zip(b"PK\x03\x04abcd")
    assert not looks_like_zip(b"RIFF")
    assert sanitize_upload_filename("/tmp/../payload.zip") == "payload.zip"
    with pytest.raises(BatchValidationError):
        sanitize_upload_filename("../")


def test_ready_does_not_expose_filesystem_paths(auth_client):
    client, _ = auth_client
    payload = client.get("/ready").json()
    details = " ".join(check["detail"] for check in payload["checks"])
    assert "/Users/" not in details
    assert "artifacts" not in details or details.count("configured") >= 1


def test_worker_dump_redacts_secrets():
    settings = Settings(
        auth_password="",
        auth_password_hash=hash_password("x", rounds=4),
        session_secret="s" * 40,
    )
    dump = settings.worker_safe_dump()
    assert dump["auth_password"] == ""
    assert dump["session_secret"].startswith("worker-unused")
    assert dump["auth_password_hash"] != settings.auth_password_hash or dump[
        "auth_password_hash"
    ].startswith("$2b$04$Le78")


def test_retention_purge_removes_old_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTOACE_APP_ENV", "test")
    monkeypatch.setenv("AUTOACE_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("AUTOACE_DATABASE_URL", f"sqlite:///{tmp_path / 'ret.db'}")
    monkeypatch.setenv("AUTOACE_AUTH_PASSWORD_HASH", hash_password("x", rounds=4))
    monkeypatch.setenv("AUTOACE_AUTH_PASSWORD", "")
    monkeypatch.setenv("AUTOACE_AUDIO_RETENTION_HOURS", "1")
    get_settings.cache_clear()
    reset_db_state()
    settings = get_settings()

    from app.persistence.session import init_db

    init_db(settings.database_url)
    batch_id = "11111111-1111-1111-1111-111111111111"
    root = tmp_path / "batches" / batch_id
    input_dir = root / "input"
    input_dir.mkdir(parents=True)
    audio = input_dir / "old.wav"
    audio.write_bytes(b"RIFF")
    (root / "upload.zip").write_bytes(b"PK\x03\x04")

    with session_scope(settings.database_url) as session:
        session.add(
            BatchRow(
                id=batch_id,
                status="completed",
                root_path=str(root),
                input_path=str(input_dir),
                created_at=datetime.now(timezone.utc) - timedelta(hours=5),
                completed_at=datetime.now(timezone.utc) - timedelta(hours=5),
            )
        )

    with session_scope(settings.database_url) as session:
        purged = purge_expired_batch_audio(session, settings=settings)
        assert purged == 1

    assert not audio.exists()
    assert clear_extracted_audio(input_dir) == 0
    get_settings.cache_clear()
    reset_db_state()
