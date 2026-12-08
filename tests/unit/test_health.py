import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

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


# ---- the checks themselves -------------------------------------------------------------


async def test_an_unreachable_database_is_reported_without_the_password():
    result = await health.check_database("postgresql://rag:s3cret-pw@127.0.0.1:1/rag")
    assert result["postgres"].startswith("error: ")
    assert result["pgvector"] == "unknown"
    assert "s3cret-pw" not in str(result)


async def test_a_garbled_connection_string_is_an_error_not_an_exception():
    result = await health.check_database("not a connection string at all=")
    assert result["postgres"].startswith("error: ")


def test_a_long_or_multiline_error_is_cut_to_its_first_line_and_200_characters():
    text = health._error(RuntimeError("first line " + "x" * 500 + "\nsecond line"))
    assert "second line" not in text
    assert len(text) == 200


class _FakeModels:
    def __init__(self, error: Exception | None) -> None:
        self._error = error

    async def list(self) -> None:
        if self._error:
            raise self._error


class _FakeOpenAI:
    error: Exception | None = None

    def __init__(self, **_: object) -> None:
        self.models = _FakeModels(type(self).error)

    async def __aenter__(self) -> "_FakeOpenAI":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


async def test_the_openai_check_is_ok_when_the_key_lists_models(monkeypatch):
    monkeypatch.setattr(health, "AsyncOpenAI", _FakeOpenAI)
    _FakeOpenAI.error = None
    assert await health.check_openai(SecretStr("k")) == {"openai": "ok"}


async def test_the_openai_check_names_the_error_type_and_never_the_key(monkeypatch):
    monkeypatch.setattr(health, "AsyncOpenAI", _FakeOpenAI)
    _FakeOpenAI.error = RuntimeError("Incorrect API key provided: sk-secret-value")
    result = await health.check_openai(SecretStr("sk-secret-value"))
    assert result == {"openai": "error: RuntimeError"}
