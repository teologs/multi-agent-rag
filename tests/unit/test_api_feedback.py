"""POST /feedback, GET /metrics and the 504 log entry, with in-memory repositories."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rag_system.api.main import app
from rag_system.api.routes import get_orchestrator
from rag_system.api.routes_feedback import get_feedback_service, get_metrics_repository
from rag_system.config import Settings, get_settings
from rag_system.feedback import FeedbackService
from rag_system.query_log import QueryLogger
from rag_system.records import DomainLog, MetricsReport, QueryLogEntry
from tests.fakes import InMemoryLearning, InMemoryQueryLog
from tests.unit.test_api_query import FakeOrchestrator

ANSWERED = QueryLogEntry(
    query_id="q1",
    query="q",
    in_scope=True,
    domains={
        "technical": DomainLog(status="answered", citations_used=2),
        "business": DomainLog(status="no_evidence"),
    },
)


class FakeMetrics:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    async def report(self, since, fallback_models=()):
        self.calls.append((since, list(fallback_models)))
        return MetricsReport(since=since, queries=3)


@pytest.fixture
def setup():
    logs, learning, metrics = InMemoryQueryLog(), InMemoryLearning(), FakeMetrics()
    clients: list[TestClient] = []

    def make(orchestrator=None, **settings) -> tuple[TestClient, InMemoryQueryLog, Any]:
        service = FeedbackService(logs, learning, learning)
        app.dependency_overrides[get_feedback_service] = lambda: service
        app.dependency_overrides[get_metrics_repository] = lambda: metrics
        app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **settings)
        if orchestrator is not None:
            app.dependency_overrides[get_orchestrator] = lambda: orchestrator
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()  # the real lifespan runs here and builds app.state
        if orchestrator is not None:
            app.state.learning = SimpleNamespace(query_logger=QueryLogger(logs))
        clients.append(client)
        return client, logs, SimpleNamespace(learning=learning, metrics=metrics)

    yield make
    for client in clients:
        client.__exit__(None, None, None)
    app.dependency_overrides.clear()
    if hasattr(app.state, "learning"):
        del app.state.learning


async def prime(logs: InMemoryQueryLog, entry: QueryLogEntry = ANSWERED) -> None:
    await logs.record(entry)


def test_feedback_is_accepted_with_202_and_reports_the_weights(setup):
    client, logs, _ = setup()
    asyncio.run(prime(logs))
    response = client.post("/feedback", json={"query_id": "q1", "rating": "down"})
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "created"
    assert body["weights"]["technical"] == pytest.approx(0.9)
    again = client.post("/feedback", json={"query_id": "q1", "rating": "up"})
    assert (again.status_code, again.json()["status"]) == (202, "updated")


def test_an_unknown_query_is_404_in_the_common_format(setup):
    client, _, _ = setup()
    response = client.post("/feedback", json={"query_id": "nope", "rating": "up"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "query_not_found"
    assert response.json()["error"]["query_id"] == response.headers["X-Query-ID"]


def test_an_out_of_scope_query_is_422(setup):
    client, logs, _ = setup()
    asyncio.run(prime(logs, QueryLogEntry(query_id="out", query="weather", in_scope=False)))
    response = client.post("/feedback", json={"query_id": "out", "rating": "up"})
    assert response.status_code == 422
    assert response.json()["error"]["details"] == [
        {"field": "query_id", "message": "no agent answered"}
    ]


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({"domains": [{"domain": "compliance", "verdict": "wrong"}]}, "domains.0.domain"),
        (
            {
                "domains": [
                    {"domain": "technical", "verdict": "good"},
                    {"domain": "technical", "verdict": "wrong"},
                ]
            },
            "domains.1.domain",
        ),
        ({"missing_domains": ["technical"]}, "missing_domains"),
    ],
)
def test_verdicts_must_fit_the_logged_answer(setup, payload, field):
    client, logs, _ = setup()
    asyncio.run(prime(logs))
    response = client.post("/feedback", json={"query_id": "q1", "rating": "down", **payload})
    assert response.status_code == 422
    assert field in [d["field"] for d in response.json()["error"]["details"]]


@pytest.mark.parametrize(
    "payload",
    [
        {"query_id": "q1", "rating": "meh"},
        {"query_id": "q1", "rating": "up", "comment": "x" * 1001},
        {"query_id": "q1", "rating": "up", "missing_domains": ["legal"]},
        {"query_id": "q1", "rating": "up", "domains": [{"domain": "technical", "verdict": "ok"}]},
        {"rating": "up"},
    ],
)
def test_malformed_feedback_is_a_422(setup, payload):
    client, logs, _ = setup()
    asyncio.run(prime(logs))
    response = client.post("/feedback", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_missing_domains_are_accepted_for_an_unanswered_domain(setup):
    client, logs, ctx = setup()
    asyncio.run(prime(logs))
    response = client.post(
        "/feedback", json={"query_id": "q1", "rating": "up", "missing_domains": ["compliance"]}
    )
    assert response.status_code == 202
    assert ctx.learning.bias["compliance"] == pytest.approx(0.1)


def test_metrics_default_to_all_and_pass_the_fallback_model(setup):
    client, _, ctx = setup(llm_primary_model="primary", llm_fallback_model="backup")
    assert client.get("/metrics").json()["queries"] == 3
    client.get("/metrics?since=24h")
    assert ctx.metrics.calls == [("all", ["backup"]), ("24h", ["backup"])]


def test_the_fallback_model_is_not_counted_when_it_is_the_primary(setup):
    client, _, ctx = setup(llm_primary_model="same", llm_fallback_model="same")
    client.get("/metrics?since=7d")
    assert ctx.metrics.calls == [("7d", [])]


@pytest.mark.parametrize("since", ["1h", "'; DROP TABLE query_log; --", "ALL"])
def test_since_is_validated_against_the_allow_list(setup, since):
    client, _, ctx = setup()
    response = client.get("/metrics", params={"since": since})
    assert response.status_code == 422
    assert ctx.metrics.calls == []


def test_a_timed_out_request_is_logged_as_504(setup):
    client, logs, _ = setup(FakeOrchestrator(delay=1), request_timeout_s=0.05, agent_timeout_s=0.01)
    response = client.post("/query", json={"query": "a slow question"})
    assert response.status_code == 504
    entry = logs.entries[response.headers["X-Query-ID"]]
    assert (entry.http_status, entry.query, entry.domains) == (504, "a slow question", {})
