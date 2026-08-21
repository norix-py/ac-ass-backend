"""API tests for the complete batch-processing backend."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.batch.processor import process_batch_files, reset_processor_state
from app.config.settings import get_settings
from app.persistence.session import reset_db_state
from audio_fixtures import sine_wave, write_wav


LABELED = {
    "emotional_tone": "neutral",
    "emotional_intensity": "low",
    "background_noise_present": False,
    "background_noise_type": "",
    "background_noise_severity": "none",
    "audio_quality": "clear",
    "speaker_overlap_present": False,
    "long_silence_present": False,
    "confidence": 0.4,
}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    artifacts = tmp_path / "artifacts"
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("AUTOACE_ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("AUTOACE_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("AUTOACE_MAX_UPLOAD_MB", "5")
    monkeypatch.setenv("AUTOACE_AUTH_USERNAME", "evaluator")
    monkeypatch.setenv("AUTOACE_AUTH_PASSWORD", "changeme")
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
        login = test_client.post(
            "/api/auth/login",
            json={"username": "evaluator", "password": "changeme"},
        )
        assert login.status_code == 200, login.text
        yield test_client

    reset_processor_state()
    reset_db_state()
    get_settings.cache_clear()


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _csv_bytes(rows: list[tuple[str, str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["name", "result_json"])
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _valid_wav_bytes(tmp_path: Path, name: str = "tone.wav") -> bytes:
    path = write_wav(tmp_path / name, sine_wave(0.4), 16000)
    return path.read_bytes()


def _create_and_upload(client: TestClient, zip_data: bytes, filename: str = "batch.zip") -> str:
    created = client.post("/api/batches")
    assert created.status_code == 200, created.text
    batch_id = created.json()["id"]
    assert created.json()["status"] == "uploaded"
    upload = client.post(
        f"/api/batches/{batch_id}/upload",
        files={"file": (filename, zip_data, "application/zip")},
    )
    assert upload.status_code == 200, upload.text
    return batch_id


def test_all_valid_batch(client: TestClient, tmp_path: Path) -> None:
    wav = _valid_wav_bytes(tmp_path, "call_001.wav")
    zdata = _zip_bytes(
        {
            "labels.csv": _csv_bytes([("call_001.wav", json.dumps(LABELED))]),
            "call_001.wav": wav,
        }
    )
    batch_id = _create_and_upload(client, zdata)

    validated = client.post(f"/api/batches/{batch_id}/validate")
    assert validated.status_code == 200, validated.text
    body = validated.json()
    assert body["status"] == "ready", body
    assert body["total_files"] == 1
    assert body["processable_count"] == 1
    assert len(body["files"]) == 1
    assert body["files"][0]["original_filename"] == "call_001.wav"
    assert body["files"][0]["status"] == "pending"

    started = client.post(f"/api/batches/{batch_id}/start")
    assert started.status_code == 200, started.text
    # BackgroundTasks run before TestClient returns from start when using sync schedule.
    status = client.get(f"/api/batches/{batch_id}").json()
    assert status["status"] == "completed", status
    assert status["completed_count"] == 1
    assert status["failed_count"] == 0
    assert status["started_at"] is not None
    assert status["completed_at"] is not None

    results = client.get(f"/api/batches/{batch_id}/results").json()
    assert len(results["results"]) == 1
    assert results["results"][0]["original_filename"] == "call_001.wav"
    assert results["results"][0]["status"] == "completed"
    assert results["results"][0]["result"]["emotional_tone"]

    one = client.get(f"/api/batches/{batch_id}/results/call_001.wav").json()
    assert one["original_filename"] == "call_001.wav"
    assert one["result"] is not None


def test_one_malformed_audio_partial_failure(client: TestClient, tmp_path: Path) -> None:
    good = _valid_wav_bytes(tmp_path, "good.wav")
    bad = b"this-is-not-audio"
    zdata = _zip_bytes(
        {
            "labels.csv": _csv_bytes(
                [
                    ("good.wav", ""),
                    ("bad.wav", ""),
                ]
            ),
            "good.wav": good,
            "bad.wav": bad,
        }
    )
    batch_id = _create_and_upload(client, zdata)
    assert client.post(f"/api/batches/{batch_id}/validate").json()["status"] == "ready"
    client.post(f"/api/batches/{batch_id}/start")
    status = client.get(f"/api/batches/{batch_id}").json()
    assert status["status"] == "completed_with_errors", status
    assert status["completed_count"] == 1
    assert status["failed_count"] >= 1
    by_name = {f["original_filename"]: f for f in status["files"]}
    assert by_name["good.wav"]["status"] == "completed"
    assert by_name["bad.wav"]["status"] == "failed"
    assert by_name["bad.wav"]["error_message"]


def test_missing_manifest_row(client: TestClient, tmp_path: Path) -> None:
    wav = _valid_wav_bytes(tmp_path)
    zdata = _zip_bytes(
        {
            "labels.csv": _csv_bytes([("listed.wav", "")]),
            "listed.wav": wav,
            "extra.wav": wav,
        }
    )
    batch_id = _create_and_upload(client, zdata)
    body = client.post(f"/api/batches/{batch_id}/validate").json()
    assert body["status"] == "ready"
    by_name = {f["original_filename"]: f for f in body["files"]}
    assert by_name["extra.wav"]["status"] == "failed"
    assert by_name["extra.wav"]["validation_status"] == "unmatched"
    assert by_name["listed.wav"]["status"] == "pending"


def test_missing_audio_file(client: TestClient, tmp_path: Path) -> None:
    wav = _valid_wav_bytes(tmp_path)
    zdata = _zip_bytes(
        {
            "labels.csv": _csv_bytes(
                [
                    ("present.wav", ""),
                    ("missing.wav", ""),
                ]
            ),
            "present.wav": wav,
        }
    )
    batch_id = _create_and_upload(client, zdata)
    body = client.post(f"/api/batches/{batch_id}/validate").json()
    assert body["status"] == "ready"
    by_name = {f["original_filename"]: f for f in body["files"]}
    assert by_name["missing.wav"]["status"] == "failed"
    assert by_name["missing.wav"]["validation_status"] == "missing"
    assert by_name["present.wav"]["status"] == "pending"


def test_duplicate_names(client: TestClient, tmp_path: Path) -> None:
    wav = _valid_wav_bytes(tmp_path)
    zdata = _zip_bytes(
        {
            "labels.csv": _csv_bytes(
                [
                    ("dup.wav", ""),
                    ("dup.wav", ""),
                ]
            ),
            "dup.wav": wav,
        }
    )
    batch_id = _create_and_upload(client, zdata)
    body = client.post(f"/api/batches/{batch_id}/validate").json()
    assert body["status"] == "ready"
    dups = [f for f in body["files"] if f["original_filename"] == "dup.wav"]
    assert dups
    assert any(f["status"] == "failed" for f in dups)
    assert any(f.get("validation_status") == "duplicate" for f in dups)


def test_unsupported_extension(client: TestClient, tmp_path: Path) -> None:
    zdata = _zip_bytes(
        {
            "labels.csv": _csv_bytes([("notes.txt", "")]),
            "notes.txt": b"hello",
        }
    )
    batch_id = _create_and_upload(client, zdata)
    body = client.post(f"/api/batches/{batch_id}/validate").json()
    assert body["status"] == "ready"
    assert len(body["files"]) >= 1
    assert body["files"][0]["status"] == "failed"
    assert body["files"][0]["validation_status"] == "unsupported"


def test_malicious_zip_paths(client: TestClient) -> None:
    zdata = _zip_bytes({"../evil.wav": b"RIFF", "labels.csv": _csv_bytes([])})
    created = client.post("/api/batches").json()["id"]
    upload = client.post(
        f"/api/batches/{created}/upload",
        files={"file": ("evil.zip", zdata, "application/zip")},
    )
    assert upload.status_code == 400
    payload = upload.json()
    assert payload["error"]["code"] == "path_traversal"
    status = client.get(f"/api/batches/{created}").json()
    assert status["status"] == "failed"


def test_partial_failure_and_downloads(client: TestClient, tmp_path: Path) -> None:
    good = _valid_wav_bytes(tmp_path, "ok.wav")
    zdata = _zip_bytes(
        {
            "labels.csv": _csv_bytes(
                [
                    ("ok.wav", json.dumps(LABELED)),
                    ("gone.wav", ""),
                ]
            ),
            "ok.wav": good,
        }
    )
    batch_id = _create_and_upload(client, zdata)
    client.post(f"/api/batches/{batch_id}/validate")
    client.post(f"/api/batches/{batch_id}/start")
    status = client.get(f"/api/batches/{batch_id}").json()
    assert status["status"] == "completed_with_errors"

    csv_resp = client.get(f"/api/batches/{batch_id}/download", params={"format": "csv"})
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "ok.wav" in csv_resp.text
    assert "gone.wav" in csv_resp.text

    json_resp = client.get(f"/api/batches/{batch_id}/download", params={"format": "json"})
    assert json_resp.status_code == 200
    payload = json_resp.json()
    assert payload["batch_id"] == batch_id
    names = {r["original_filename"] for r in payload["results"]}
    assert names == {"ok.wav", "gone.wav"}
    by_name = {r["original_filename"]: r for r in payload["results"]}
    assert by_name["ok.wav"]["result"] is not None
    assert by_name["gone.wav"]["error_message"]


def test_start_returns_processing_and_schedules_work(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduled: list[str] = []

    def _record(batch_id: str, *, settings=None) -> None:
        scheduled.append(batch_id)

    monkeypatch.setattr("app.api.routes.batches.schedule_batch_processing", _record)
    wav = _valid_wav_bytes(tmp_path)
    zdata = _zip_bytes({"labels.csv": _csv_bytes([("a.wav", "")]), "a.wav": wav})
    batch_id = _create_and_upload(client, zdata)
    client.post(f"/api/batches/{batch_id}/validate")
    started = client.post(f"/api/batches/{batch_id}/start")
    assert started.status_code == 200
    assert started.json()["status"] == "processing"
    assert started.json()["started_at"] is not None
    assert scheduled == [batch_id]
