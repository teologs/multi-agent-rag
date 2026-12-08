"""The document endpoints on a real service over an in-memory store."""

import logging
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from rag_system.api.main import app
from rag_system.api.routes_documents import get_knowledge_base, warn_if_open
from rag_system.config import Settings, get_settings
from rag_system.errors import EmbeddingUnavailable
from rag_system.knowledge_base import KnowledgeBaseService
from tests.fakes import HashingEmbeddings, InMemoryVectorStore

DOC = """---
doc_id: TECH-NEW-001
title: Rollout tips
domain: technical
---
# Rollout tips

Always start with a canary release and watch the error rate for ten minutes.
"""
CHANGED = DOC.replace("ten minutes", "fifteen minutes")
MARKDOWN = {"Content-Type": "text/markdown"}
KEY = {"X-Admin-Key": "s3cret"}


class FailingEmbeddings(HashingEmbeddings):
    async def aembed_documents(self, texts):
        raise EmbeddingUnavailable("down")


@pytest.fixture
def make_client():
    clients: list[TestClient] = []

    def make(*, embeddings=None, **settings) -> TestClient:
        store = InMemoryVectorStore(embeddings)
        service = KnowledgeBaseService(store, max_doc_bytes=settings.get("max_doc_bytes", 200_000))
        app.dependency_overrides[get_knowledge_base] = lambda: service
        app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **settings)
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)
    app.dependency_overrides.clear()


def error(response) -> dict[str, Any]:
    body: dict[str, Any] = response.json()["error"]
    assert body["query_id"] == response.headers["X-Query-ID"]
    return body


def test_a_markdown_document_is_created_then_unchanged_then_a_new_version(make_client):
    client = make_client()
    created = client.post("/documents", content=DOC, headers=MARKDOWN)
    assert created.status_code == 201
    assert created.json() == {
        "doc_id": "TECH-NEW-001",
        "version": 1,
        "outcome": "created",
        "chunks": 1,
        "retired_versions": [],
    }
    again = client.post("/documents", content=DOC, headers=MARKDOWN)
    assert (again.status_code, again.json()["outcome"]) == (200, "unchanged")
    changed = client.post("/documents", content=CHANGED, headers=MARKDOWN)
    assert (changed.status_code, changed.json()["version"], changed.json()["retired_versions"]) == (
        201,
        2,
        [1],
    )


def test_a_json_body_with_content_works_and_charset_is_ignored(make_client):
    response = make_client().post("/documents", json={"content": DOC})
    assert response.status_code == 201
    assert (
        make_client()
        .post(
            "/documents",
            content=DOC.encode(),
            headers={"Content-Type": "text/markdown; charset=utf-8"},
        )
        .status_code
        == 201
    )


@pytest.mark.parametrize(
    ("kwargs", "status", "code"),
    [
        (
            {"content": DOC, "headers": {"Content-Type": "text/plain"}},
            415,
            "unsupported_media_type",
        ),
        ({"content": DOC}, 415, "unsupported_media_type"),
        (
            {"content": "{}", "headers": {"Content-Type": "application/json"}},
            422,
            "invalid_document",
        ),
        (
            {"content": "[1]", "headers": {"Content-Type": "application/json"}},
            422,
            "invalid_document",
        ),
        (
            {"content": "{nope", "headers": {"Content-Type": "application/json"}},
            422,
            "invalid_document",
        ),
        ({"content": b"\xff\xfe", "headers": MARKDOWN}, 422, "invalid_document"),
        ({"content": "# no front matter", "headers": MARKDOWN}, 422, "invalid_document"),
    ],
)
def test_bad_requests_get_the_common_error_format(make_client, kwargs, status, code):
    response = make_client().post("/documents", **kwargs)
    assert response.status_code == status
    assert error(response)["code"] == code


def test_an_invalid_document_lists_every_field(make_client):
    bad = DOC.replace("TECH-NEW-001", "bad id").replace("domain: technical", "domain: legal")
    response = make_client().post("/documents", content=bad, headers=MARKDOWN)
    fields = {d["field"] for d in error(response)["details"]}
    assert fields == {"doc_id", "domain"}


def test_a_document_over_the_limit_is_413(make_client):
    client = make_client(max_doc_bytes=100)
    response = client.post("/documents", content=DOC * 5, headers=MARKDOWN)
    assert (response.status_code, error(response)["code"]) == (413, "payload_too_large")
    just_over = client.post("/documents", json={"content": "x" * 150})
    assert just_over.status_code == 413


def test_a_stale_explicit_version_is_a_409(make_client):
    client = make_client()
    client.post("/documents", content=DOC, headers=MARKDOWN)
    stale = CHANGED.replace("domain: technical", "domain: technical\nversion: 1")
    response = client.post("/documents", content=stale, headers=MARKDOWN)
    assert (response.status_code, error(response)["code"]) == (409, "document_conflict")


def test_an_embedding_outage_is_a_503_with_retry_after(make_client):
    client = make_client(embeddings=FailingEmbeddings())
    response = client.post("/documents", content=DOC, headers=MARKDOWN)
    assert (response.status_code, error(response)["code"]) == (503, "embedding_unavailable")
    assert response.headers["Retry-After"]


@pytest.mark.parametrize("headers", [{}, {"X-Admin-Key": "wrong"}, {"X-Admin-Key": ""}])
def test_writes_need_the_admin_key_when_one_is_configured(make_client, headers):
    client = make_client(admin_api_key="s3cret")
    for response in (
        client.post("/documents", content=DOC, headers={**MARKDOWN, **headers}),
        client.post("/documents/TECH-NEW-001/retire", headers=headers),
        client.delete("/documents/TECH-NEW-001", headers=headers),
    ):
        assert response.status_code == 401
        assert error(response)["code"] == "unauthorized"


def test_the_right_key_is_accepted_and_reads_never_need_one(make_client):
    client = make_client(admin_api_key="s3cret")
    assert client.post("/documents", content=DOC, headers={**MARKDOWN, **KEY}).status_code == 201
    assert client.get("/documents").status_code == 200
    assert client.get("/documents/TECH-NEW-001").status_code == 200


def test_listing_filters_by_domain_and_status_and_rejects_bad_filters(make_client):
    client = make_client()
    client.post("/documents", content=DOC, headers=MARKDOWN)
    client.post("/documents", content=CHANGED, headers=MARKDOWN)
    assert [d["version"] for d in client.get("/documents").json()] == [1, 2]
    assert [d["version"] for d in client.get("/documents?status=active").json()] == [2]
    assert client.get("/documents?domain=business").json() == []
    bad = client.get("/documents?domain=legal")
    assert bad.status_code == 422
    assert error(bad)["code"] == "invalid_request"
    assert client.get("/documents?status=gone").status_code == 422


def test_get_one_document_lists_its_versions_without_embeddings(make_client):
    client = make_client()
    client.post("/documents", content=DOC, headers=MARKDOWN)
    body = client.get("/documents/TECH-NEW-001").json()
    assert body[0]["doc_id"] == "TECH-NEW-001"
    assert "embedding" not in body[0]
    missing = client.get("/documents/NOPE-DOC-001")
    assert (missing.status_code, error(missing)["code"]) == (404, "document_not_found")


def test_retire_then_retire_again_is_a_404_and_a_version_can_be_chosen(make_client):
    client = make_client()
    client.post("/documents", content=DOC, headers=MARKDOWN)
    assert client.post("/documents/TECH-NEW-001/retire").json() == {"retired": 1}
    assert client.post("/documents/TECH-NEW-001/retire").status_code == 404
    assert client.post("/documents/TECH-NEW-001/retire?version=1").status_code == 404
    assert client.post("/documents/TECH-NEW-001/retire?version=0").status_code == 422


def test_delete_returns_204_then_404(make_client):
    client = make_client()
    client.post("/documents", content=DOC, headers=MARKDOWN)
    assert client.delete("/documents/TECH-NEW-001?version=1").status_code == 204
    assert client.delete("/documents/TECH-NEW-001").status_code == 404


def test_a_retired_chunk_still_resolves_with_its_status(make_client):
    client = make_client()
    client.post("/documents", content=DOC, headers=MARKDOWN)
    store_service = app.dependency_overrides[get_knowledge_base]()
    chunk_ids = [c for c in store_service._store._chunks[("TECH-NEW-001", 1)]]
    chunk_id = chunk_ids[0].chunk_id
    assert client.get(f"/chunks/{chunk_id}").json()["document_status"] == "active"
    client.post("/documents/TECH-NEW-001/retire")
    retired = client.get(f"/chunks/{chunk_id}")
    assert retired.status_code == 200
    assert retired.json()["document_status"] == "retired"
    assert "embedding" not in retired.json()
    assert client.get(f"/chunks/{uuid4()}").status_code == 404
    assert client.get("/chunks/not-a-uuid").status_code == 422


def test_an_unset_key_logs_a_warning_and_a_set_key_does_not(caplog):
    with caplog.at_level(logging.WARNING):
        warn_if_open(Settings(_env_file=None))
    assert "write endpoints are open" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        warn_if_open(Settings(_env_file=None, admin_api_key="k"))
    assert caplog.text == ""
