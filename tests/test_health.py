from fastapi.testclient import TestClient

from app.main import app
from app.ml_readiness import MlReadinessSnapshot, set_ml_readiness_snapshot

client = TestClient(app)


def test_health_endpoint_ok() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "service" in payload
    assert "version" in payload


def test_ready_endpoint_ok_without_ml() -> None:
    """Unit tests disable ML heads — readiness is app-only."""
    set_ml_readiness_snapshot(
        MlReadinessSnapshot(
            status="not_required",
            asr_ready=None,
            semantic_ready=None,
            acoustic_ser_ready=None,
            linguistic_required=False,
            acoustic_ser_required=False,
        )
    )
    response = client.get("/ready")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["ml_status"] == "not_required"
    assert payload["asr_ready"] is None
    assert payload["semantic_ready"] is None
    assert payload["acoustic_ser_ready"] is None
    names = {check["name"] for check in payload["checks"]}
    assert "artifacts_dir" in names
    assert "database" in names
    assert "ml_providers" in names
    assert all(check["ok"] for check in payload["checks"])


def test_ml_readiness_snapshot_public_fields() -> None:
    snap = MlReadinessSnapshot(
        status="unavailable",
        asr_ready=False,
        semantic_ready=True,
        acoustic_ser_ready=True,
        linguistic_required=True,
        acoustic_ser_required=True,
        fallback_detected=True,
        detail="asr_stub",
        model_ids={"asr": "base"},
    )
    public = snap.to_public_dict()
    assert public["asr_ready"] is False
    assert public["semantic_ready"] is True
    assert public["acoustic_ser_ready"] is True
    assert public["fallback_detected"] is True
    assert "path" not in str(public).lower() or "model_ids" in public
    assert public["ready"] is False


def test_backend_starts_openapi() -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()
    assert "/health" in spec["paths"]
    assert "/ready" in spec["paths"]


def test_batch_routes_are_registered() -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/api/batches" in paths
    assert "/api/batches/{batch_id}/upload" in paths
    assert "/api/batches/{batch_id}/validate" in paths
    assert "/api/batches/{batch_id}/start" in paths
    assert "/api/batches/{batch_id}" in paths
    assert "/api/batches/{batch_id}/results" in paths
    assert "/api/batches/{batch_id}/download" in paths


def test_unknown_route_returns_json_error() -> None:
    response = client.get("/definitely-missing")
    assert response.status_code == 404
    assert "error" in response.json()
