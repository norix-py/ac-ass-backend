"""Smoke tests for the System D backend API."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_backend_process_serves_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
