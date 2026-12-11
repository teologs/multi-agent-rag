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
from rag_system.records import (
    DocumentWeight,
    DomainLog,
    LoggedCitation,
    MetricsReport,
    QueryLogEntry,
)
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
    citations=[
        LoggedCitation(
            marker=1, chunk_id="c1", doc_id="TECH-DEP-001", version=1, domain="technical"
        ),
        LoggedCitation(
            marker=2, chunk_id="c2", doc_id="TECH-WIKI-001", version=1, domain="technical"
        ),
    ],
)


class FakeMetrics:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def report(self, since):
        self.calls.append(since)
        return MetricsReport(
            since=since,
            queries=3,
            document_weights=[DocumentWeight(doc_id="BIZ-BUD-001", version=2, weight=0.41)],
        )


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
    assert body["weights"]["technical"] == 1.0  # a rating alone moves nothing
    assert body["document_weights"] == []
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


def test_the_old_missing_domains_field_is_accepted_and_changes_nothing(setup):
    client, logs, ctx = setup()
    asyncio.run(prime(logs))
    response = client.post(
        "/feedback", json={"query_id": "q1", "rating": "up", "missing_domains": ["compliance"]}
    )
    assert response.status_code == 202
    assert "routing_bias_raised" not in response.json()
    assert "missing_domains" not in ctx.learning.feedback["q1"].model_dump()


def test_a_down_rating_with_flags_on_a_source_and_on_the_answer(setup):
    client, logs, ctx = setup()
    asyncio.run(prime(logs))
    response = client.post(
        "/feedback",
        json={
            "query_id": "q1",
            "rating": "down",
            "flags": [{"flag": "incorrect", "marker": 2}, {"flag": "missing_information"}],
            "comment": "The wiki is out of date and the policy is missing.",
        },
    )
    assert response.status_code == 202
    body = response.json()
    assert body["weights"] == {"technical": 1.0, "business": 1.0, "compliance": 1.0}
    assert body["document_weights"] == [
        {"doc_id": "TECH-WIKI-001", "version": 1, "weight": pytest.approx(0.8)}
    ]  # the flagged source's document, not its domain
    assert ctx.learning.feedback["q1"].comment.startswith("The wiki")


def test_the_old_flag_name_is_still_accepted(setup):
    client, logs, ctx = setup()
    asyncio.run(prime(logs))
    response = client.post(
        "/feedback",
        json={
            "query_id": "q1",
            "rating": "down",
            "flags": [{"flag": "wrong_or_outdated", "marker": 1}],
        },
    )
    assert response.status_code == 202
    assert ctx.learning.feedback["q1"].flags[0].flag == "incorrect"
    assert response.json()["document_weights"][0]["doc_id"] == "TECH-DEP-001"


def test_a_marker_the_answer_does_not_have_is_a_422_with_a_clear_message(setup):
    client, logs, _ = setup()
    asyncio.run(prime(logs))
    response = client.post(
        "/feedback",
        json={"query_id": "q1", "rating": "down", "flags": [{"flag": "not_relevant", "marker": 9}]},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_feedback"
    assert response.json()["error"]["details"] == [
        {
            "field": "flags.0.marker",
            "message": "the answer has no source [9] (its sources: [1], [2])",
        }
    ]


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        (
            {"rating": "up", "flags": [{"flag": "did_not_answer"}]},
            "flags",
        ),
        ({"rating": "down", "flags": [{"flag": "not_relevant"}]}, "flags.0"),
        ({"rating": "down", "flags": [{"flag": "missing_information", "marker": 1}]}, "flags.0"),
        ({"rating": "down", "flags": [{"flag": "rude"}]}, "flags.0.flag"),
    ],
)
def test_flags_that_make_no_sense_are_a_422(setup, payload, field):
    client, logs, _ = setup()
    asyncio.run(prime(logs))
    response = client.post("/feedback", json={"query_id": "q1", **payload})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert field in [d["field"] for d in response.json()["error"]["details"]]


def test_metrics_default_to_all_time(setup):
    client, _, ctx = setup()
    body = client.get("/metrics").json()
    assert body["queries"] == 3
    assert body["document_weights"] == [{"doc_id": "BIZ-BUD-001", "version": 2, "weight": 0.41}]
    client.get("/metrics?since=24h")
    assert ctx.metrics.calls == ["all", "24h"]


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


def test_metrics_need_the_admin_key_when_one_is_set(setup):
    client, _, ctx = setup(admin_api_key="secret")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert ctx.metrics.calls == []
    assert client.get("/metrics", headers={"X-Admin-Key": "secret"}).status_code == 200
    # giving feedback stays open to users
    assert client.post("/feedback", json={"query_id": "nope", "rating": "up"}).status_code == 404
