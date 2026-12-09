"""POST /query with a fake orchestrator injected through ``dependency_overrides``."""

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rag_system.api.main import app
from rag_system.api.routes import get_orchestrator
from rag_system.config import Settings, get_settings
from rag_system.schemas import DomainStatus, QueryResponse


def response_with(*statuses: str) -> QueryResponse:
    return QueryResponse(
        query_id="from-orchestrator",
        in_scope=True,
        answer="An answer [1].",
        citations=[],
        domains=[
            DomainStatus(domain=f"d{i}", sub_query="q", status=s) for i, s in enumerate(statuses)
        ],
        total_ms=5,
    )


class FakeOrchestrator:
    def __init__(self, result=None, delay: float = 0, error: Exception | None = None):
        self.result = result or response_with("answered")
        self.delay = delay
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def run(self, query, *, debug=False, query_id=None, preset=None, flags=None):
        self.calls.append({"query": query, "debug": debug, "query_id": query_id, "preset": preset})
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def make_client():
    clients: list[TestClient] = []

    def make(orchestrator: FakeOrchestrator, **settings) -> TestClient:
        app.dependency_overrides[get_orchestrator] = lambda: orchestrator
        if settings:
            app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **settings)
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)
    app.dependency_overrides.clear()


def test_query_returns_the_orchestrator_response_with_a_matching_id_header(make_client):
    fake = FakeOrchestrator()
    response = make_client(fake).post("/query", json={"query": "  How do I roll back?  "})
    assert response.status_code == 200
    assert response.json()["answer"] == "An answer [1]."
    call = fake.calls[0]
    assert call["query"] == "How do I roll back?", "input is stripped"
    assert call["query_id"] == response.headers["X-Query-ID"], "one id for header, logs and run"


def test_debug_flag_is_passed_through(make_client):
    fake = FakeOrchestrator()
    make_client(fake).post("/query", json={"query": "q", "debug": True})
    assert fake.calls[0]["debug"] is True


def test_a_named_preset_is_passed_to_the_orchestrator(make_client):
    fake = FakeOrchestrator()
    make_client(fake).post("/query", json={"query": "q", "preset": "rerank"})
    assert fake.calls[0]["preset"] == "rerank"


def test_no_preset_means_the_configured_default(make_client):
    fake = FakeOrchestrator()
    make_client(fake).post("/query", json={"query": "q"})
    assert fake.calls[0]["preset"] is None


def test_an_unknown_preset_is_a_422_that_lists_the_valid_ones(make_client):
    fake = FakeOrchestrator()
    response = make_client(fake).post("/query", json={"query": "q", "preset": "nope"})
    assert response.status_code == 422
    detail = response.json()["error"]["details"][0]
    assert detail["field"] == "preset"
    assert "naive_2step" in detail["message"]
    assert fake.calls == []


def test_flags_cannot_be_sent_over_http(make_client):
    fake = FakeOrchestrator()
    make_client(fake).post("/query", json={"query": "q", "flags": {"rerank": "llm"}})
    assert fake.calls[0]["preset"] is None  # unknown body fields are ignored, never applied


@pytest.mark.parametrize("payload", [{"query": ""}, {"query": "   "}, {}, {"query": 5}])
def test_invalid_input_is_a_422_in_the_common_error_format(make_client, payload):
    fake = FakeOrchestrator()
    response = make_client(fake).post("/query", json=payload)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_request"
    assert error["query_id"]
    assert error["details"][0]["field"] == "query"
    assert fake.calls == []


def test_overlong_input_is_rejected(make_client):
    response = make_client(FakeOrchestrator()).post("/query", json={"query": "a" * 2001})
    assert response.status_code == 422
    assert "at most 2000" in response.json()["error"]["details"][0]["message"]


def test_one_failed_domain_is_still_a_200(make_client):
    client = make_client(FakeOrchestrator(response_with("answered", "error")))
    assert client.post("/query", json={"query": "q"}).status_code == 200


def test_every_needed_domain_failing_is_a_503_with_retry_after(make_client):
    client = make_client(FakeOrchestrator(response_with("error", "timeout", "unavailable")))
    response = client.post("/query", json={"query": "q"})
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert response.json()["error"]["code"] == "knowledge_base_unavailable"


def test_unavailable_domains_alone_are_not_a_failure(make_client):
    client = make_client(FakeOrchestrator(response_with("unavailable")))
    assert client.post("/query", json={"query": "q"}).status_code == 200


def test_a_run_over_the_time_limit_is_a_504(make_client):
    client = make_client(FakeOrchestrator(delay=1), request_timeout_s=0.05, agent_timeout_s=0.01)
    response = client.post("/query", json={"query": "q"})
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "timeout"


def test_unexpected_errors_are_a_generic_500_without_internals(make_client):
    client = make_client(FakeOrchestrator(error=RuntimeError("secret internal detail")))
    response = client.post("/query", json={"query": "q"})
    assert response.status_code == 500
    assert "secret" not in response.text
    error = response.json()["error"]
    assert error["code"] == "internal_error"
    assert error["query_id"] == response.headers["X-Query-ID"]
