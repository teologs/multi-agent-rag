import pytest
from fastapi.testclient import TestClient

from rag_system import health
from rag_system.api.main import app


def fake_db(result: dict[str, str] | None = None):
    """An async stand-in for ``health.check_database``."""

    async def check(dsn):
        return result or {"postgres": "ok", "pgvector": "ok"}

    return check


@pytest.fixture
def client():
    with TestClient(app) as c:  # runs lifespan: also proves settings load at startup
        yield c


def test_health_ok(client, monkeypatch):
    monkeypatch.setattr(health, "check_database", fake_db())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "checks": {"postgres": "ok", "pgvector": "ok"}}


def test_health_503_when_postgres_down(client, monkeypatch):
    monkeypatch.setattr(
        health,
        "check_database",
        fake_db({"postgres": "error: connection refused", "pgvector": "unknown"}),
    )
    response = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"]["postgres"].startswith("error")


def test_health_503_when_pgvector_missing(client, monkeypatch):
    monkeypatch.setattr(
        health,
        "check_database",
        fake_db({"postgres": "ok", "pgvector": "error: extension 'vector' is not installed"}),
    )
    assert client.get("/health").status_code == 503


def test_deep_health_checks_openai_only_when_asked(client, monkeypatch):
    monkeypatch.setattr(health, "check_database", fake_db())

    async def bad_openai(key):
        return {"openai": "error: AuthenticationError"}

    monkeypatch.setattr(health, "check_openai", bad_openai)
    assert client.get("/health").status_code == 200
    deep = client.get("/health", params={"deep": "true"})
    assert deep.status_code == 503
    assert deep.json()["checks"]["openai"] == "error: AuthenticationError"
